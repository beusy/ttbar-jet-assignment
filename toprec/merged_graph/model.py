"""Merged assignment graph with directed jet-pair updates."""
from itertools import combinations

import torch
from torch import nn


# Node, encoder/head hidden, head bottleneck, directed pair state.
PAIR_WIDTHS = (112, 168, 88, 56)
# Ablations (MergedGraph(ablate=...)): standardised inputs set to 0 (their mean), or a smaller H.
#   h_tags   H's tag inputs: W-pair b-tag sum, W-pair min / max / validity of UParT quark-vs-gluon and
#            charm-vs-light, the b's log b-tag (physical.cpp hh)
#   h_kin    H's kinematic inputs: W and top mass pulls, dR, pT, pT asymmetry, dR to the lepton
#   logodds  the 15 tag log-odds among the per-jet inputs (features.py, columns 39-53)
#   small_h  H with hidden widths 48 and 24 instead of 168 and 88
ABLATIONS = ("h_tags", "h_kin", "logodds", "small_h")
H_TAGS, H_KIN = [2, *range(13, 22)], [0, 1, *range(3, 13)]
# Jet inputs that get bin codes (MergedGraph(ple_bins=K)): the 5 kinematic and 17 tag inputs and the 15 tag
# log-odds; not the 17 validity flags (columns 22-38).
PLE_COLS = [*range(22), *range(39, 54)]


def bin_codes(x, edges):
    """Piecewise-linear encoding (Gorishniy et al., arXiv:2203.05556): for every feature, K numbers in [0, 1], how
    far x has got through each of K bins between training quantiles, so crowded value ranges get spread out.
    x [..., F], edges [F, K + 1] -> [..., F * K]. Tied edges (repeated quantiles) become a step."""
    lo, hi = edges[:, :-1], edges[:, 1:]
    return ((x.unsqueeze(-1) - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1).flatten(-2)


def mlp(*widths, final_relu=True):
    blocks = []
    for i, (n_in, n_out) in enumerate(zip(widths, widths[1:])):
        blocks.append(nn.Linear(n_in, n_out))
        if final_relu or i < len(widths) - 2:
            blocks.append(nn.ReLU())
    return nn.Sequential(*blocks)


class PairUpdate(nn.Module):
    """Dense form of Prince's directed PairUpdate, excluding all self edges."""
    def __init__(self, node_dim, dim):
        super().__init__()
        self.node = nn.Linear(node_dim, dim)
        self.mlp = nn.Sequential(nn.Linear(3 * dim, dim), nn.LayerNorm(dim),
                                 nn.GELU(), nn.Linear(dim, dim))
        self.ln_in = nn.LayerNorm(dim)
        self.ab = nn.Linear(dim, 2 * dim)
        self.ln_out = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, pair, node, mask):
        u = self.node(node)
        ui, uj = u.unsqueeze(2), u.unsqueeze(1)
        pair = pair + self.mlp(torch.cat((pair, ui + uj, ui * uj), dim=-1))
        a, b = self.ab(self.ln_in(pair)).chunk(2, dim=-1)
        # For jet pairs i != j, the zero diagonal excludes k = i and k = j.
        tri = torch.einsum("bikd,bjkd->bijd", a * mask, b * mask) / node.size(1)
        return (pair + self.out(self.ln_out(tri))) * mask


class MergedGraph(nn.Module):
    def __init__(self, widths=PAIR_WIDTHS, pairwise=False, ablate=(), ple_bins=0):
        super().__init__()
        d, hidden, small, p = widths
        self.rounds = 2
        self.pair_dim = p
        self.pairwise = pairwise
        self.ablate = set(ablate)
        assert self.ablate <= set(ABLATIONS), self.ablate
        if self.ablate:   # saved with the weights, so from_state_dict rebuilds the same model
            self.register_buffer("ablation", torch.tensor([a in self.ablate for a in ABLATIONS]))
        self.ple_bins = ple_bins
        if ple_bins:      # bin edges: training quantiles, set by train.py before training; saved with the weights
            self.register_buffer("ple_edges", torch.zeros(len(PLE_COLS), ple_bins + 1))
        if pairwise:
            # Links of the leptonic b to each hadronic jet: an assignment (b, q, q', l) also gets P(b, l) + Q(q, l)
            # + Q(q', l). Each term is an MLP over one ordered jet pair, so the cost grows with n^2, not with the
            # n * C(n-1, 2) * (n-3) assignments. Inputs, in this order: jet i, jet l, their product, the pair inputs,
            # the event, the pair state (pair_scores applies the first layer block by block).
            pin = 3 * d + 6 + p + 32
            self.P = mlp(pin, small, 1, final_relu=False)
            self.Q = mlp(pin, small, 1, final_relu=False)
        self.event = mlp(7, 32)
        self.jet = mlp(86 + len(PLE_COLS) * ple_bins, hidden, d)
        self.message = mlp(2 * d + 6 + p, d, d)
        self.update = mlp(2 * d, d)
        self.H = mlp(3 * d + 54 + 2 * p, *((48, 24) if "small_h" in self.ablate else (hidden, small)), 1,
                     final_relu=False)
        self.L = mlp(d + 38, hidden, small, 1, final_relu=False)
        if p:
            self.pair_encoder = nn.Linear(6, p)
            self.pair_updates = nn.ModuleList(PairUpdate(d, p) for _ in range(self.rounds))
        for n in range(4, 11):
            h = [(b, i, j) for b in range(n) for i, j in combinations(range(n), 2)
                 if b != i and b != j]
            legal = [(k, l) for k, triple in enumerate(h) for l in range(n)
                     if l not in triple]
            self.register_buffer(f"h_{n}", torch.tensor(h).T.contiguous(), persistent=False)
            self.register_buffer(f"legal_{n}", torch.tensor(legal).T.contiguous(), persistent=False)
            mask = (~torch.eye(n, dtype=torch.bool))[None, :, :, None]
            self.register_buffer(f"mask_{n}", mask, persistent=False)

    def hadronic_inputs(self, node, h, event, pair, indices):
        bh, q1, q2 = indices
        u, v = node[:, q1], node[:, q2]
        hx = [node[:, bh], u + v, (u - v).abs(), h, event.expand(-1, len(bh), -1)]
        if pair is not None:
            # The W is unordered. Average directions within each edge, then sum
            # the two b-to-daughter relations before assembling the H readout.
            undirected = 0.5 * (pair + pair.transpose(1, 2))
            hx.extend((undirected[:, q1, q2],
                       undirected[:, bh, q1] + undirected[:, bh, q2]))
        return torch.cat(hx, dim=-1)

    def forward(self, jets, event, edge, h, l):
        n = jets.size(1)
        if self.ablate & {"logodds", "h_tags", "h_kin"}:
            jets, h = jets.clone(), h.clone()
            if "logodds" in self.ablate:
                jets[..., 39:] = 0
            for name, cols in (("h_tags", H_TAGS), ("h_kin", H_KIN)):
                if name in self.ablate:
                    h[..., cols] = 0
        if self.ple_bins:
            jets = torch.cat((jets, bin_codes(jets[..., PLE_COLS], self.ple_edges)), dim=-1)
        mask = getattr(self, f"mask_{n}")
        event = self.event(event).unsqueeze(1)
        node = self.jet(torch.cat((jets, event.expand(-1, n, -1)), dim=-1))
        pair = self.pair_encoder(edge) * mask if self.pair_dim else None
        for r in range(self.rounds):
            parts = [node.unsqueeze(2).expand(-1, -1, n, -1),
                     node.unsqueeze(1).expand(-1, n, -1, -1), edge]
            if pair is not None:
                parts.append(pair)
            msg = self.message(torch.cat(parts, dim=-1))
            mean = (msg * mask).sum(dim=2) / (n - 1)
            node = node + self.update(torch.cat((node, mean), dim=-1))
            if pair is not None:
                pair = self.pair_updates[r](pair, node, mask)
        hx = self.hadronic_inputs(node, h, event, pair, getattr(self, f"h_{n}"))
        lx = torch.cat((node, l, event.expand(-1, n, -1)), dim=-1)
        hi, li = getattr(self, f"legal_{n}")
        score = self.H(hx).squeeze(-1)[:, hi] + self.L(lx).squeeze(-1)[:, li]
        if self.pairwise:
            P, Q = self.pair_scores(node, edge, event, pair)
            bh, q1, q2 = (t[hi] for t in getattr(self, f"h_{n}"))
            score = score + P[:, bh, li] + Q[:, q1, li] + Q[:, q2, li]
        return score

    def pair_scores(self, node, edge, event, pair):
        """P and Q [B, n, n] for jet i (dim 1) with the leptonic b l (dim 2). Equal to running self.P and self.Q on
        the concatenated pair input, but the first layer is applied block by block: the jet-i, jet-l and event
        blocks once per jet or event, only the product, pair-input and pair-state blocks once per pair, so the wide
        per-pair input is never built. P and Q share the pass by stacking their first layers."""
        d = node.size(-1)
        W = torch.cat((self.P[0].weight, self.Q[0].weight))
        Wi, Wl, Wil, We, Wev, Wp = W.split([d, d, d, 6, 32, self.pair_dim], dim=1)
        bias = torch.cat((self.P[0].bias, self.Q[0].bias))
        h = ((node @ Wi.T).unsqueeze(2) + (node @ Wl.T + event @ Wev.T + bias).unsqueeze(1)
             + (node.unsqueeze(2) * node.unsqueeze(1)) @ Wil.T + edge @ We.T)
        if pair is not None:
            h = h + pair @ Wp.T
        hp, hq = h.relu().split(self.P[0].out_features, dim=-1)
        return self.P[2](hp).squeeze(-1), self.Q[2](hq).squeeze(-1)


def from_state_dict(state):
    """A MergedGraph matching a saved state dict (with or without the pairwise terms), weights loaded."""
    ablate = [a for a, on in zip(ABLATIONS, state["ablation"].tolist()) if on] if "ablation" in state else ()
    ple_bins = state["ple_edges"].shape[1] - 1 if "ple_edges" in state else 0
    model = MergedGraph(pairwise=any(k.startswith("P.") for k in state), ablate=ablate, ple_bins=ple_bins)
    model.load_state_dict(state)
    return model
