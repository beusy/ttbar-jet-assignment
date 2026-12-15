"""Message-passing backbones.

All six architectures share one residual stack so they are directly comparable:

    gcn          GCNConv            - spectral baseline, ignores edge features
    sage         SAGEConv           - GraphSAGE, ignores edge features
    gatv2        GATv2Conv          - dynamic attention, uses edge features
    gine         GINEConv           - GIN with edge features (most expressive MPNN)
    edgeconv     EdgeConvE          - ParticleNet-style edge MLP, uses edge features
    transformer  TransformerConv    - graph transformer with edge-aware attention
"""
from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GATv2Conv, GCNConv, GINEConv, SAGEConv, TransformerConv

from .layers import MLP, EdgeConvE, Norm, PairUpdate, make_activation, mlp_norm, pair_layout

EDGE_AWARE = {"gatv2", "gine", "edgeconv", "transformer"}


def make_conv(kind: str, dim: int, edge_dim: int | None, m: dict) -> nn.Module:
    heads = int(m.get("heads", 4))
    attn_drop = float(m.get("attn_dropout", 0.0))
    act, norm = m["activation"], m["norm"]
    if kind == "gcn":
        return GCNConv(dim, dim, add_self_loops=True, normalize=True)
    if kind == "sage":
        return SAGEConv(dim, dim, aggr=m.get("aggr", "mean"))
    if kind == "gatv2":
        return GATv2Conv(dim, dim // heads, heads=heads, concat=True, edge_dim=edge_dim,
                         dropout=attn_drop, add_self_loops=True)
    if kind == "gine":
        if edge_dim is None:
            raise ValueError("gine needs edge features (graph.edge_features)")
        # pass the inner nn.Sequential: GINEConv infers its input width from the first Linear
        return GINEConv(MLP([dim, dim, dim], act=act, norm=mlp_norm(norm)).net, train_eps=True,
                        edge_dim=edge_dim)
    if kind == "transformer":
        return TransformerConv(dim, dim // heads, heads=heads, concat=True, beta=True,
                               edge_dim=edge_dim, dropout=attn_drop)
    if kind == "edgeconv":
        return EdgeConvE(dim, edge_dim, act=act, norm=norm, aggr=m.get("aggr", "mean"),
                         dropout=float(m.get("dropout", 0.0)))
    raise ValueError(f"unknown conv '{kind}'")


class GNNBackbone(nn.Module):
    """encoder -> [conv -> norm -> act -> dropout -> (+residual)] x L -> (jumping knowledge)"""

    def __init__(self, in_dim: int, edge_in_dim: int, m: dict):
        super().__init__()
        H = int(m["hidden_dim"])
        self.kind = m["conv"]
        self.uses_edges = self.kind in EDGE_AWARE
        self.residual = bool(m.get("residual", True))
        self.jk = bool(m.get("jumping_knowledge", False))
        act, norm = m["activation"], m["norm"]

        self.node_encoder = MLP([in_dim, H, H], act=act, norm=mlp_norm(norm))
        self.edge_dim = int(m["edge_hidden_dim"]) if edge_in_dim else None
        self.edge_encoder = (MLP([edge_in_dim, self.edge_dim, self.edge_dim], act=act, norm=mlp_norm(norm))
                             if edge_in_dim else None)

        L = int(m["num_layers"])
        self.convs = nn.ModuleList(
            make_conv(self.kind, H, self.edge_dim if self.uses_edges else None, m) for _ in range(L)
        )
        self.norms = nn.ModuleList(Norm(norm, H) for _ in range(L))
        self.act = make_activation(act)
        self.dropout = nn.Dropout(float(m.get("dropout", 0.0)))
        self.out_dim = H * (L + 1) if self.jk else H
        # model.pair_update: the edge states are updated after every layer (pairformer-style) instead
        # of being encoded once; the convs read the current states (needs a fully connected graph)
        self.pair_update = bool(m.get("pair_update", False))
        if self.pair_update:
            if not self.uses_edges or self.edge_dim is None:
                raise ValueError("model.pair_update needs an edge-aware conv and graph.edge_features")
            tri = bool(m.get("pair_triangle", True))
            self.pair_layers = nn.ModuleList(PairUpdate(H, self.edge_dim, act, norm, tri) for _ in range(L))

    def encode_edges(self, edge_attr: torch.Tensor | None) -> torch.Tensor | None:
        if self.edge_encoder is None or edge_attr is None:
            return None
        return self.edge_encoder(edge_attr)

    def forward(self, x, edge_index, edge_attr, batch, mid=None, mid_after: int | None = None,
                return_pairs: bool = False):
        """mid(h) -> h is called after layer `mid_after` (1-based), e.g. to feed triplet-head
        context back into message passing (task.triplet.refine).
        return_pairs (model.pair_update): also return (final edge states [E, D], pair_layout(...))."""
        h = self.node_encoder(x)
        e = self.encode_edges(edge_attr) if self.uses_edges else None
        layout = pair_layout(edge_index, batch) if self.pair_update else None
        hs = [h]
        for layer, (conv, norm) in enumerate(zip(self.convs, self.norms), start=1):
            out = conv(h, edge_index, e) if self.uses_edges else conv(h, edge_index)
            out = self.dropout(self.act(norm(out, batch)))
            h = h + out if self.residual else out
            if mid is not None and layer == mid_after:
                h = mid(h)
            if self.pair_update:
                e = self.pair_layers[layer - 1](e, h, edge_index, layout)
            hs.append(h)
        h = torch.cat(hs, dim=-1) if self.jk else h
        return (h, (e, layout)) if return_pairs else h
