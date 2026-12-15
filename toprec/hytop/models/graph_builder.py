"""On-device graph construction and pairwise (edge) features.

Edges are built per batch with dense [B, M, M] masks (M = largest event in the
batch, ~10-20 jets), which is a few kB per event and fully vectorised on GPU.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from ..config import PHYSICS_EDGE_FEATURES

EPS = 1e-8


def wrap_phi(dphi: torch.Tensor) -> torch.Tensor:
    return torch.remainder(dphi + math.pi, 2 * math.pi) - math.pi


def to_dense(values: torch.Tensor, batch: torch.Tensor, local: torch.Tensor, B: int, M: int,
             fill: float = 0.0) -> torch.Tensor:
    shape = (B, M) + tuple(values.shape[1:])
    out = values.new_full(shape, fill)
    out[batch, local] = values
    return out


def decode_kinematics(x_raw: torch.Tensor, kin: dict):
    """Physical (pt, eta, phi, mass | None, energy | None) from the stored columns.

    Undoes log1p storage (expm1) and sin/cos phi encoding (atan2); invalid (NaN)
    values become 0 so pairwise features stay finite.
    """
    def col(i: int) -> torch.Tensor:
        return torch.nan_to_num(x_raw[:, i].float())

    pt = col(kin["pt"])
    pt = (torch.expm1(pt) if kin.get("pt_expm1") else pt).clamp_min(0)
    eta = col(kin["eta"]).clamp(-10, 10)
    phi = col(kin["phi"]) if "phi" in kin else torch.atan2(col(kin["sin_phi"]), col(kin["cos_phi"]))
    if "mass" in kin:
        m = col(kin["mass"])
        return pt, eta, phi, (torch.expm1(m) if kin.get("mass_expm1") else m).clamp_min(0), None
    e = col(kin["energy"])
    return pt, eta, phi, None, (torch.expm1(e) if kin.get("energy_expm1") else e)


def four_vectors(x_raw: torch.Tensor, kin: dict) -> torch.Tensor:
    """[N, 4] (E, px, py, pz)."""
    pt, eta, phi, m, e = decode_kinematics(x_raw, kin)
    px, py, pz = pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta)
    if e is None:
        e = torch.sqrt(px**2 + py**2 + pz**2 + m**2)
    return torch.stack([e, px, py, pz], dim=-1)


def invariant_mass_sq(p4: torch.Tensor) -> torch.Tensor:
    return p4[..., 0] ** 2 - p4[..., 1] ** 2 - p4[..., 2] ** 2 - p4[..., 3] ** 2


class GraphBuilder(nn.Module):
    def __init__(self, mode: str, k: int, self_loops: bool, edge_features: list[str],
                 kin: dict[str, int] | None, n_features: int):
        super().__init__()
        self.mode = mode
        self.k = int(k)
        self.self_loops = self_loops
        self.edge_features = list(edge_features)
        self.kin = kin
        self.n_features = n_features
        self.edge_dim = sum(n_features if f == "diff" else 1 for f in self.edge_features)
        self.needs_kin = any(f in PHYSICS_EDGE_FEATURES for f in self.edge_features)

    # ------------------------------------------------------------------ edges
    @torch.no_grad()
    def build_edges(self, x_raw, x_norm, batch, ptr, max_nodes: int) -> torch.Tensor:
        dev = x_raw.device
        B, M, N = ptr.numel() - 1, max_nodes, x_raw.size(0)
        local = torch.arange(N, device=dev) - ptr[batch]
        valid = torch.zeros(B, M, dtype=torch.bool, device=dev)
        valid[batch, local] = True
        pair = valid.unsqueeze(2) & valid.unsqueeze(1)  # [B, M(dst), M(src)]
        if not self.self_loops:
            pair &= ~torch.eye(M, dtype=torch.bool, device=dev)

        n_neigh = M if self.self_loops else M - 1
        if self.mode == "knn" and self.k < n_neigh:
            if self.kin is not None:
                _, eta_n, phi_n, _, _ = decode_kinematics(x_raw, self.kin)
                eta = to_dense(eta_n, batch, local, B, M)
                phi = to_dense(phi_n, batch, local, B, M)
                dist = (eta.unsqueeze(2) - eta.unsqueeze(1)) ** 2 + \
                    wrap_phi(phi.unsqueeze(2) - phi.unsqueeze(1)) ** 2
            else:
                pos = to_dense(x_norm.float(), batch, local, B, M)
                dist = torch.cdist(pos, pos) ** 2
            dist = dist.masked_fill(~pair, float("inf"))
            nn_idx = dist.topk(self.k, dim=-1, largest=False).indices
            pair = torch.zeros_like(pair).scatter_(-1, nn_idx, True) & pair

        b, i, j = pair.nonzero(as_tuple=True)
        src, dst = ptr[b] + j, ptr[b] + i  # message flows src -> dst
        return torch.stack([src, dst], dim=0)

    # ------------------------------------------------------------------ edge features
    @torch.no_grad()
    def edge_attr(self, x_raw, x_norm, src, dst) -> torch.Tensor | None:
        if not self.edge_features:
            return None
        cols = []
        if self.needs_kin:
            k = self.kin
            pt, eta, phi, _, _ = decode_kinematics(x_raw, k)
            deta = eta[dst] - eta[src]
            dphi = wrap_phi(phi[dst] - phi[src])
            dr = torch.sqrt(deta**2 + dphi**2)
            pt_min = torch.minimum(pt[src], pt[dst])
            if "log_m2" in self.edge_features:
                p4 = four_vectors(x_raw, k)
                m2 = invariant_mass_sq(p4[src] + p4[dst])
        for f in self.edge_features:
            if f == "deta":
                cols.append(deta)
            elif f == "dphi":
                cols.append(dphi)
            elif f == "log_dr":
                cols.append(torch.log(dr + EPS))
            elif f == "log_kt":
                cols.append(torch.log(pt_min * dr + EPS))
            elif f == "log_z":
                cols.append(torch.log(pt_min / (pt[src] + pt[dst] + EPS) + EPS))
            elif f == "log_m2":
                cols.append(torch.log(m2.clamp_min(EPS)))
            elif f == "diff":
                cols.append(x_norm[dst].float() - x_norm[src].float())
        return torch.cat([c.unsqueeze(1) if c.dim() == 1 else c for c in cols], dim=1)

    def forward(self, x_raw, x_norm, batch, ptr, max_nodes: int):
        edge_index = self.build_edges(x_raw, x_norm, batch, ptr, max_nodes)
        return edge_index, self.edge_attr(x_raw, x_norm, edge_index[0], edge_index[1])
