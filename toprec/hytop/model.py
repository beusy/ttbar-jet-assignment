"""Two-stage HyTOP. A graph network updates jets, lepton, missing momentum and their pairs. A quick head ranks
every legal assignment and a joint head rescores the best of them."""
import math
import re

import torch
import torch.nn.functional as F
from torch import nn

from ..merged_graph.features import topology
from ..merged_graph.model import PairUpdate
from .data import FEATURES

NODE, PAIR, LAYERS, DROPOUT = 96, 64, 4, 0.1
SHORTLIST, SHORTLIST_7_JETS = 40, 100
EPS = 1e-8


def mlp(*widths, dropout=0.0):
    layers = []
    for n_in, n_out in zip(widths, widths[1:-1]):
        layers += [nn.Linear(n_in, n_out), nn.LayerNorm(n_out), nn.GELU()]
        if dropout:
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers, nn.Linear(*widths[-2:]))


# Kinematics. Four-vectors are (E, px, py, pz) and directions are (eta, phi).
def four_vectors(x):
    """Four-vectors [..., 4] and directions [..., 2] of the nodes. Empty slots become zero vectors."""
    log_pt, log_mass, eta, sin_phi, cos_phi = x[..., :5].nan_to_num().unbind(-1)
    pt, mass = torch.expm1(log_pt).clamp_min(0), torch.expm1(log_mass).clamp_min(0)
    eta, phi = eta.clamp(-10, 10), torch.atan2(sin_phi, cos_phi)
    px, py, pz = pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta)
    energy = torch.sqrt(px**2 + py**2 + pz**2 + mass**2)
    return torch.stack((energy, px, py, pz), -1), torch.stack((eta, phi), -1)


def mass2(p):
    return p[..., 0] ** 2 - p[..., 1] ** 2 - p[..., 2] ** 2 - p[..., 3] ** 2


def transverse(p):
    return torch.sqrt(p[..., 1] ** 2 + p[..., 2] ** 2)


def direction(p):
    return torch.stack((torch.asinh(p[..., 3] / transverse(p).clamp_min(EPS)), torch.atan2(p[..., 2], p[..., 1])), -1)


def separation(a, b):
    """Differences in eta and phi (wrapped) and the distance between two directions."""
    deta, dphi = (a - b).unbind(-1)
    dphi = torch.remainder(dphi + math.pi, 2 * math.pi) - math.pi
    return deta, dphi, torch.sqrt(deta**2 + dphi**2)


def pair_features(p, d):
    """[B, M, M, 6] inputs of the pair from node i (dim 1) to node j (dim 2)."""
    deta, dphi, dr = separation(d[:, None], d[:, :, None])
    pt = transverse(p)
    pt_i, pt_j = pt[:, :, None], pt[:, None]
    low = torch.minimum(pt_i, pt_j)
    return torch.stack((deta, dphi, torch.log(dr + EPS), torch.log(low * dr + EPS),
                        torch.log(low / (pt_i + pt_j + EPS) + EPS),
                        torch.log(mass2(p[:, :, None] + p[:, None]).clamp_min(EPS))), -1)


def assignment_features(p, d, event, jets):
    """[R, 16] log masses, momenta and distances of the assignments jets [R, 4] = (b_had, q, q', b_lep).
    They do not change when q and q' are exchanged."""
    b, q1, q2, l = (p[event, j] for j in jets.T)
    db, dq1, dq2, dl = (d[event, j] for j in jets.T)
    lepton, met, d_lepton = p[event, -2], p[event, -1], d[event, -2]
    w, bl = q1 + q2, l + lepton
    top = w + b
    bq1, bq2 = mass2(b + q1), mass2(b + q2)
    # Squared transverse mass of the leptonic b, lepton and missing momentum.
    energy = torch.sqrt(mass2(bl).clamp_min(0) + transverse(bl) ** 2) + transverse(met)
    mt2 = energy**2 - ((bl + met)[:, 1:3] ** 2).sum(1)
    values = (mass2(top), mass2(w), torch.minimum(bq1, bq2), torch.maximum(bq1, bq2), transverse(top),
              separation(dq1, dq2)[2], separation(db, direction(w))[2],
              mass2(w + l), mass2(b + l), separation(dl, direction(top))[2], transverse(l),
              mass2(b + lepton), separation(db, d_lepton)[2], mass2(bl), separation(dl, d_lepton)[2], mt2)
    return torch.log(torch.stack(values, 1).clamp_min(EPS))


class Standardize(nn.Module):
    """Subtract the training mean, divide by the standard deviation and clip at 10."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("std", torch.ones(width))

    def fit(self, rows):
        self.mean.copy_(rows.mean(0))
        self.std.copy_(rows.std(0))

    def forward(self, x):
        return ((x - self.mean) / self.std).clamp(-10, 10)


class EdgeConv(nn.Module):
    """Mean over the other nodes i of MLP(h_j, h_i - h_j, e_ij), the message from node i to node j."""

    def __init__(self):
        super().__init__()
        self.mlp = mlp(2 * NODE + PAIR, NODE, NODE, dropout=DROPOUT)

    def forward(self, node, pair, mask, n):
        target = node[:, None].expand(-1, node.size(1), -1, -1)
        message = self.mlp(torch.cat((target, node[:, :, None] - target, pair), -1))
        return (message * mask).sum(1) / (n - 1).squeeze(1)


class QuickHead(nn.Module):
    """Small score of one assignment, cheap enough for all of them."""

    def __init__(self, width=8):
        super().__init__()
        self.proj = nn.Linear(NODE, 3 * width)
        self.mlp = mlp(5 * width + 16, 32, 1)

    def forward(self, node, event, jets, physics):
        b, q, l = self.proj(node).chunk(3, -1)
        b, q1, q2, l = b[event, jets[:, 0]], q[event, jets[:, 1]], q[event, jets[:, 2]], l[event, jets[:, 3]]
        return self.mlp(torch.cat((b, q1 + q2, q1 * q2, l, l * b, physics), -1)).squeeze(-1)


class JointHead(nn.Module):
    """Score of one shortlisted assignment from its jets, its physics inputs and five learned pair states."""

    def __init__(self, width=64):
        super().__init__()
        self.proj_b, self.proj_q, self.proj_l = (nn.Linear(NODE, width) for _ in range(3))
        self.pair_norm = nn.LayerNorm(5 * PAIR)
        self.mlp = mlp(7 * width + 16 + 5 * PAIR, 64, 32, 1, dropout=DROPOUT)

    def forward(self, node, event, jets, physics, pair):
        ib, i1, i2, il = jets.T
        b, l = self.proj_b(node)[event, ib], self.proj_l(node)[event, il]
        q1, q2 = self.proj_q(node)[event, i1], self.proj_q(node)[event, i2]
        w = q1 + q2
        pairs = torch.cat((pair[event, i1, i2], pair[event, ib, i1] + pair[event, ib, i2], pair[event, ib, -2],
                           pair[event, ib, il], pair[event, il, -2]), -1)
        return self.mlp(torch.cat((b, w, q1 * q2, b * w, l, l * b, l * w, physics, self.pair_norm(pairs)),
                                  -1)).squeeze(-1)


class HyTOP(nn.Module):
    def __init__(self):
        super().__init__()
        self.normalizer = Standardize(len(FEATURES))
        self.edge_normalizer = Standardize(6)
        self.assignment_normalizer = Standardize(16)
        # The 33 scores and log-odds come with a flag that says whether the node has the value.
        self.node_encoder = mlp(len(FEATURES) + 33, NODE, NODE)
        self.edge_encoder = mlp(6, PAIR, PAIR)
        self.convs = nn.ModuleList(EdgeConv() for _ in range(LAYERS))
        self.norms = nn.ModuleList(nn.LayerNorm(NODE) for _ in range(LAYERS))
        self.pair_layers = nn.ModuleList(PairUpdate(NODE, PAIR) for _ in range(LAYERS))
        # Used by the training loss only: the role of each node and three relations of each pair.
        self.role_head = mlp(NODE, 64, 4, dropout=DROPOUT)
        self.pair_head = mlp(PAIR, PAIR, 3)
        self.joint_head = JointHead()
        self.quick_head = QuickHead()
        for n in range(4, 11):
            self.register_buffer(f"assignments_{n}", torch.from_numpy(topology(n)), persistent=False)

    def legal(self, x):
        """All assignments for the largest event [C, 4], and (event, index) of those each event has."""
        table = getattr(self, f"assignments_{x.size(1) - 2}")
        jets = (~x[:, :-2, 0].isnan()).sum(1)
        return table, jets, *(table.amax(1) < jets[:, None]).nonzero(as_tuple=True)

    def encode(self, x, p, d):
        present = ~x[..., 0].isnan()
        mask = present[:, :, None] & present[:, None] & ~torch.eye(x.size(1), dtype=torch.bool, device=x.device)
        mask, n = mask.unsqueeze(-1), present.sum(1)[:, None, None, None]
        flags = (~x[..., 5:38].isnan()).to(x.dtype)
        node = self.node_encoder(torch.cat((self.normalizer(x).nan_to_num(), flags), -1))
        pair = self.edge_encoder(self.edge_normalizer(pair_features(p, d))) * mask
        for conv, norm, pair_layer in zip(self.convs, self.norms, self.pair_layers):
            node = node + F.dropout(F.gelu(norm(conv(node, pair, mask, n))), DROPOUT, self.training)
            pair = pair_layer(pair, node, mask, n)
        return node, pair + pair.transpose(1, 2)

    def forward(self, x):
        """x [B, J + 2, 41] holds the jets (NaN in empty slots), the lepton and the missing momentum.

        Assignments are rows of the table (b_had, q, q', b_lep). Scores of absent assignments are -inf.
        shortlist [B, K] gives the table row of each joint score."""
        p, d = four_vectors(x)
        node, pair = self.encode(x, p, d)
        table, jets, event, row = self.legal(x)
        quick = x.new_full((len(x), len(table)), -torch.inf)
        physics = self.assignment_normalizer(assignment_features(p, d, event, table[row]))
        quick[event, row] = self.quick_head(node, event, table[row], physics).float()

        top, shortlist = quick.detach().topk(min(SHORTLIST_7_JETS, len(table)), 1)
        size = torch.where(jets >= 7, SHORTLIST_7_JETS, SHORTLIST)
        keep = top.isfinite() & (torch.arange(top.size(1), device=x.device) < size[:, None])
        event, rank = keep.nonzero(as_tuple=True)
        chosen = table[shortlist[event, rank]]
        joint = torch.full_like(top, -torch.inf)
        physics = self.assignment_normalizer(assignment_features(p, d, event, chosen))
        joint[event, rank] = self.joint_head(node, event, chosen, physics, pair).float()
        return {"table": table, "quick": quick, "shortlist": shortlist, "joint": joint,
                "roles": self.role_head(node), "pairs": self.pair_head(pair)}


# The released weights come from older code with other layer names.
RELEASED_NAMES = {
    r"^backbone\.": "", r"\.(net|norm)\.": ".", r"^head\.": "role_head.", r"^pair_aux_head\.": "pair_head.",
    r"^triplet_head\.": "quick_head.", r"^triplet_normalizer\.": "assignment_normalizer.",
}


def load_model(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "model" in state:
        unused = ("log_mask", "flag_idx", "fitted")
        state = {name: value for name, value in state["model"].items() if not name.endswith(unused)}
        for old, new in RELEASED_NAMES.items():
            state = {re.sub(old, new, name): value for name, value in state.items()}
    model = HyTOP()
    model.load_state_dict(state)
    return model
