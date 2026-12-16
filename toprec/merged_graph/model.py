"""Merged assignment graph with directed jet-pair updates."""
from itertools import combinations

import torch
from torch import nn


# Node, encoder/head hidden, head bottleneck, directed pair state.
PAIR_WIDTHS = (112, 168, 88, 56)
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
    """Directed pair update without self edges. n is the number of nodes of each event."""
    def __init__(self, node_dim, dim):
        super().__init__()
        self.node = nn.Linear(node_dim, dim)
        self.mlp = nn.Sequential(nn.Linear(3 * dim, dim), nn.LayerNorm(dim),
                                 nn.GELU(), nn.Linear(dim, dim))
        self.ln_in = nn.LayerNorm(dim)
        self.ab = nn.Linear(dim, 2 * dim)
        self.ln_out = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, pair, node, mask, n):
        u = self.node(node)
        ui, uj = u.unsqueeze(2), u.unsqueeze(1)
        pair = pair + self.mlp(torch.cat((pair, ui + uj, ui * uj), dim=-1))
        a, b = self.ab(self.ln_in(pair)).chunk(2, dim=-1)
        # For jet pairs i != j, the zero diagonal excludes k = i and k = j.
        tri = torch.einsum("bikd,bjkd->bijd", a * mask, b * mask) / n
        return (pair + self.out(self.ln_out(tri))) * mask


class MergedGraph(nn.Module):
    def __init__(self, widths=PAIR_WIDTHS, ple_bins=0):
        super().__init__()
        d, hidden, small, p = widths
        self.rounds = 2
        self.pair_dim = p
        self.ple_bins = ple_bins
        if ple_bins:      # bin edges: training quantiles, set by train.py before training; saved with the weights
            self.register_buffer("ple_edges", torch.zeros(len(PLE_COLS), ple_bins + 1))
        self.event = mlp(7, 32)
        self.jet = mlp(86 + len(PLE_COLS) * ple_bins, hidden, d)
        self.message = mlp(2 * d + 6 + p, d, d)
        self.update = mlp(2 * d, d)
        self.H = mlp(3 * d + 54 + 2 * p, hidden, small, 1, final_relu=False)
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
                pair = self.pair_updates[r](pair, node, mask, n)
        hx = self.hadronic_inputs(node, h, event, pair, getattr(self, f"h_{n}"))
        lx = torch.cat((node, l, event.expand(-1, n, -1)), dim=-1)
        hi, li = getattr(self, f"legal_{n}")
        return self.H(hx).squeeze(-1)[:, hi] + self.L(lx).squeeze(-1)[:, li]


def from_state_dict(state):
    """The plain or binned MergedGraph that matches a saved state dict, with its weights."""
    model = MergedGraph(ple_bins=state["ple_edges"].shape[1] - 1 if "ple_edges" in state else 0)
    model.load_state_dict(state)
    return model
