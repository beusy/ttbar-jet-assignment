"""Building blocks: activations, norms, MLPs, normalisers, custom convolutions."""
from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GraphNorm, InstanceNorm, MessagePassing


def make_activation(name: str) -> nn.Module:
    return {
        "relu": nn.ReLU,
        "gelu": nn.GELU,
        "silu": nn.SiLU,
        "leaky_relu": lambda: nn.LeakyReLU(0.1),
        "elu": nn.ELU,
    }[name]()


class Norm(nn.Module):
    """Uniform interface norm(x, batch) over node-wise and graph-aware norms."""

    def __init__(self, kind: str, dim: int):
        super().__init__()
        self.kind = kind
        if kind == "batch":
            self.norm = nn.BatchNorm1d(dim)
        elif kind == "layer":
            self.norm = nn.LayerNorm(dim)
        elif kind == "graph":
            self.norm = GraphNorm(dim)
        elif kind == "instance":
            self.norm = InstanceNorm(dim, affine=True)
        elif kind == "none":
            self.norm = nn.Identity()
        else:
            raise ValueError(f"unknown norm '{kind}'")

    def forward(self, x: torch.Tensor, batch: torch.Tensor | None = None) -> torch.Tensor:
        if self.kind in ("graph", "instance"):
            return self.norm(x, batch)
        return self.norm(x)


def mlp_norm(kind: str) -> str:
    """MLPs act on node/edge rows without graph structure: use batch/layer only."""
    return kind if kind in ("batch", "layer", "none") else "layer"


class MLP(nn.Module):
    """Linear -> Norm -> Act -> Dropout blocks; the last layer is a plain Linear."""

    def __init__(self, dims: list[int], act: str = "gelu", norm: str = "layer",
                 dropout: float = 0.0, plain_last: bool = True):
        super().__init__()
        layers: list[nn.Module] = []
        n = len(dims) - 1
        for i in range(n):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < n - 1 or not plain_last:
                if norm != "none":
                    layers.append(nn.BatchNorm1d(dims[i + 1]) if norm == "batch" else nn.LayerNorm(dims[i + 1]))
                layers.append(make_activation(act))
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ----------------------------------------------------------------------------- normalisers
class FeatureNormalizer(nn.Module):
    """log1p on selected columns, standardisation with TRAIN statistics (fitted on
    valid values only), invalid (NaN) entries reset to 0 afterwards, and optional
    0/1 validity flags appended as extra inputs.

    Statistics are buffers, so they travel inside every checkpoint: inference
    needs no separate stats file.
    """

    def __init__(self, n_features: int, stats: dict | None = None, clip: float | None = None,
                 flag_features: list[str] | None = None):
        super().__init__()
        self.clip = clip
        self.register_buffer("mean", torch.zeros(n_features))
        self.register_buffer("std", torch.ones(n_features))
        self.register_buffer("log_mask", torch.zeros(n_features, dtype=torch.bool))
        flag_idx = []
        if stats is not None:
            names = stats["feature_names"]
            if len(names) != n_features:
                raise ValueError(f"stats have {len(names)} features, model expects {n_features}")
            self.mean.copy_(torch.tensor(stats["mean"], dtype=torch.float32))
            self.std.copy_(torch.tensor(stats["std"], dtype=torch.float32))
            for f in stats["log_features"]:
                self.log_mask[names.index(f)] = True
            flag_idx = [names.index(f) for f in flag_features or []]
        elif flag_features:
            raise ValueError("validity flags need the feature names from stats")
        self.register_buffer("flag_idx", torch.tensor(flag_idx, dtype=torch.long))
        self.out_dim = n_features + len(flag_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flags = (~torch.isnan(x[:, self.flag_idx])).to(x.dtype) if self.flag_idx.numel() else None
        x = torch.where(self.log_mask, torch.log1p(x.clamp_min(0)), x)
        x = (x - self.mean) / self.std
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)  # invalid -> 0 after standardising
        if self.clip:
            x = x.clamp(-self.clip, self.clip)
        return torch.cat([x, flags], dim=1) if flags is not None else x


class EdgeNormalizer(nn.Module):
    """Standardises edge features; statistics fitted once on training batches.
    enabled=False (preprocessing.standardize: false) passes the features through unchanged."""

    def __init__(self, dim: int, clip: float | None = 10.0, enabled: bool = True):
        super().__init__()
        self.clip = clip
        self.enabled = enabled
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
        self.register_buffer("fitted", torch.zeros((), dtype=torch.bool))

    @torch.no_grad()
    def fit(self, samples: list[torch.Tensor]) -> None:
        e = torch.cat([s.float() for s in samples], dim=0)
        self.mean.copy_(e.mean(0))
        self.std.copy_(e.std(0).clamp_min(1e-6))
        self.fitted.fill_(True)

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return e
        e = (e - self.mean) / self.std
        return e.clamp(-self.clip, self.clip) if self.clip else e


# ----------------------------------------------------------------------------- custom conv
class EdgeConvE(MessagePassing):
    """EdgeConv (DGCNN / ParticleNet style) that also consumes edge features:
        h_i' = AGG_j  MLP([h_i, h_j - h_i, e_ij])
    """

    def __init__(self, dim: int, edge_dim: int | None, act: str, norm: str, aggr: str = "mean",
                 dropout: float = 0.0):
        super().__init__(aggr=aggr)
        in_dim = 2 * dim + (edge_dim or 0)
        self.mlp = MLP([in_dim, dim, dim], act=act, norm=mlp_norm(norm), dropout=dropout)

    def forward(self, x, edge_index, edge_attr=None):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr):
        parts = [x_i, x_j - x_i]
        if edge_attr is not None:
            parts.append(edge_attr)
        return self.mlp(torch.cat(parts, dim=-1))


def pair_layout(edge_index: torch.Tensor, batch: torch.Tensor):
    """Dense [B, M, M] addressing of the directed edges of a batch of graphs.

    Returns (flat [E] = position of edge i->j in B*M*M, flat index of the reverse edge j->i [E],
    B, M = largest graph, nodes per graph [B]). Needs every edge inside one graph.
    """
    counts = torch.bincount(batch)
    B, M = counts.numel(), int(counts.max())
    ptr = torch.zeros(B + 1, dtype=torch.long, device=batch.device)
    ptr[1:] = torch.cumsum(counts, 0)
    src, dst = edge_index
    g = batch[src]
    li, lj = src - ptr[g], dst - ptr[g]
    return (g * M + li) * M + lj, (g * M + lj) * M + li, B, M, counts


class PairUpdate(nn.Module):
    """Pairformer-style update of the pair (edge) states e_ij, after a node update:

        e_ij += MLP([e_ij, u_i + u_j, u_i * u_j])                 u = Linear(h): node -> pair
        e_ij += W_o LN( sum_k (A LN(e))_ik * (B LN(e))_jk / n )  triangle term over every third object k

    The triangle term lets the pair (i, j) see how both objects relate to every other object of the
    event (e.g. whether a third jet restores m_W). Absent edges (padding, self pairs) count as zero.
    """

    def __init__(self, node_dim: int, dim: int, act: str, norm: str, triangle: bool = True):
        super().__init__()
        self.node = nn.Linear(node_dim, dim)
        self.mlp = MLP([3 * dim, dim, dim], act=act, norm=mlp_norm(norm))
        self.triangle = triangle
        if triangle:
            self.ln_in = nn.LayerNorm(dim)
            self.ab = nn.Linear(dim, 2 * dim)
            self.ln_out = nn.LayerNorm(dim)
            self.out = nn.Linear(dim, dim)

    def forward(self, e: torch.Tensor, h: torch.Tensor, edge_index: torch.Tensor, layout) -> torch.Tensor:
        src, dst = edge_index
        u = self.node(h)
        e = e + self.mlp(torch.cat([e, u[src] + u[dst], u[src] * u[dst]], dim=-1))
        if self.triangle:
            flat, _, B, M, n = layout
            D = e.size(1)
            a, b = self.ab(self.ln_in(e)).chunk(2, dim=-1)
            A = a.new_zeros(B * M * M, D).index_copy(0, flat, a).view(B, M, M, D)
            Bm = b.new_zeros(B * M * M, D).index_copy(0, flat, b).view(B, M, M, D)
            t = torch.einsum("bikd,bjkd->bijd", A, Bm) / n.to(A.dtype).view(B, 1, 1, 1)
            e = e + self.out(self.ln_out(t.reshape(B * M * M, D)[flat]))
        return e
