"""Hyperedge head: scores every candidate assignment of an event as one unit.

Two variants (task.triplet.with_b_lep):
  * triplet    (b, {q, q'})         n * C(n-1, 2) candidates            (12 for 4 jets, 360 for 10)
  * quadruplet (b, {q, q'}, b_lep)  n * C(n-1, 2) * (n-3) candidates    (12 for 4 jets, 2520 for 10)

Every candidate is scored by an MLP that is symmetric under q <-> q', and a softmax over
the candidates of each event gives P(this is the true assignment). Training uses
cross-entropy against the single true candidate, so the network learns the joint
assignment directly instead of per-jet labels.

Candidates are laid out densely per batch as [B, C_M] (C_M = candidates of the largest
event in the batch); slots that don't exist in a smaller event get a large negative score.
"""
from __future__ import annotations

import itertools

import torch
from torch import nn

from .graph_builder import EPS, decode_kinematics, four_vectors, invariant_mass_sq, wrap_phi
from .layers import MLP, mlp_norm

NEG = -1e9  # score of non-existent candidate slots (finite: keeps log-softmax NaN-free)
TRIPLET_FEATURES = ["log_m2_bqq", "log_m2_qq", "log_m2_bq_min", "log_m2_bq_max",
                    "log_pt_bqq", "log_dr_qq", "log_dr_b_qq"]
# extra features of the leptonic b (no lepton/MET in the inputs yet, so only jet-jet quantities):
# does b_lep + W also look like a top (competing hypothesis), b_had-b_lep mass, separation, pT
B_LEP_FEATURES = ["log_m2_lqq", "log_m2_bl", "log_dr_l_bqq", "log_pt_l"]
# with the charged lepton as a node: b_had-lepton (a real b_had is usually far from it / heavy),
# and for the quadruplet head the leptonic side: m(b_lep, lepton) <~ 153 GeV, dR, and the
# transverse mass of b_lep + lepton + MET (<~ m_top)
LEPTON_FEATURES = ["log_m2_b_lep", "log_dr_b_lep"]
B_LEP_LEPTON_FEATURES = ["log_m2_blep_lep", "log_dr_blep_lep"]
B_LEP_MET_FEATURES = ["log_mt2_blep_lep_met"]
# radiation context (task.triplet.radiation_features): the jets OUTSIDE the candidate. k_W = the other
# jet closest to either W jet (a final-state-radiation candidate), k_b = the other jet closest to the b;
# does adding it bring m_W / m_top back to their peaks?
RADIATION_FEATURES = ["log_dr_near_w", "log_m2_qqk", "log_m2_bqqk_w", "log_dr_near_b", "log_m2_bqqk_b"]

_TABLES: dict = {}


def feature_names(with_b_lep: bool, lepton: bool = False, met: bool = False,
                  radiation: bool = False) -> list[str]:
    names = TRIPLET_FEATURES + (B_LEP_FEATURES if with_b_lep else [])
    if lepton:
        names += LEPTON_FEATURES
        if with_b_lep:
            names += B_LEP_LEPTON_FEATURES + (B_LEP_MET_FEATURES if met else [])
    if radiation:
        names += RADIATION_FEATURES
    return names


def combo_table(M: int, device, with_b_lep: bool = False):
    """Candidate assignments for up to M nodes.

    Returns combos [C, k] = (b, q, q'[, l]) local indices with q < q' (k = 3 or 4), the
    largest index in each combo [C] (a combo exists in an n-node event iff that is < n),
    and a lookup [M]*k mapping (b, q, q'[, l]) -> combo id (-1 if not a valid combo).
    """
    k = 4 if with_b_lep else 3
    M = max(int(M), k)
    key = (M, str(device), with_b_lep)
    if key not in _TABLES:
        combos = []
        for j, q in itertools.combinations(range(M), 2):
            for b in range(M):
                if b in (j, q):
                    continue
                if not with_b_lep:
                    combos.append((b, j, q))
                    continue
                combos.extend((b, j, q, l) for l in range(M) if l not in (b, j, q))
        c = torch.tensor(combos, dtype=torch.long)
        lookup = torch.full((M,) * k, -1, dtype=torch.long)
        lookup[tuple(c.T)] = torch.arange(len(c))
        _TABLES[key] = (c.to(device), c.max(1).values.to(device), lookup.to(device))
    return _TABLES[key]


def candidates(ptr: torch.Tensor, M: int, with_b_lep: bool = False, sizes: torch.Tensor | None = None):
    """Flat list of the candidates that exist in each event of the batch.

    `sizes` = number of jets per event (jets are stored first in every event); default: all
    nodes. Lepton / MET nodes after the jets are therefore never part of a candidate.
    Returns (graph id [R], combo id [R], global node indices [R, k]) and the combo table.
    """
    combos, cmax, lookup = combo_table(M, ptr.device, with_b_lep)
    if sizes is None:
        sizes = ptr[1:] - ptr[:-1]
    g, c = (cmax[None, :] < sizes[:, None]).nonzero(as_tuple=True)
    return g, c, ptr[g][:, None] + combos[c], combos, lookup


def _eta_phi(p4: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    pt = torch.sqrt(p4[:, 1] ** 2 + p4[:, 2] ** 2).clamp_min(EPS)
    return torch.asinh(p4[:, 3] / pt), torch.atan2(p4[:, 2], p4[:, 1])


def _dr(eta1, phi1, eta2, phi2):
    return torch.sqrt((eta1 - eta2) ** 2 + wrap_phi(phi1 - phi2) ** 2)


def _pt(p4: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(p4[:, 1] ** 2 + p4[:, 2] ** 2)


def triplet_features(x_raw: torch.Tensor, kin: dict, idx: torch.Tensor,
                     lep: torch.Tensor | None = None, met: torch.Tensor | None = None,
                     others: torch.Tensor | None = None) -> torch.Tensor:
    """Physics of each candidate (idx [R, 3|4] global nodes), symmetric under q <-> q'.

    lep / met: global node index of the event's lepton / MET for every candidate [R] (optional).
    others: [R, M] global indices of the event's other jets (not in the candidate), -1 = none;
            adds RADIATION_FEATURES.
    Returns [R, len(feature_names(idx.size(1) == 4, lep is not None, met is not None, others is not None))].
    """
    bi, qi, qk = idx[:, 0], idx[:, 1], idx[:, 2]
    _, eta, phi, _, _ = decode_kinematics(x_raw, kin)
    p4 = four_vectors(x_raw, kin).float()
    w = p4[qi] + p4[qk]
    top = w + p4[bi]
    m2_bq1 = invariant_mass_sq(p4[bi] + p4[qi])
    m2_bq2 = invariant_mass_sq(p4[bi] + p4[qk])
    pt_top = torch.sqrt(top[:, 1] ** 2 + top[:, 2] ** 2)
    dr_qq = _dr(eta[qi], phi[qi], eta[qk], phi[qk])
    eta_w, phi_w = _eta_phi(w)
    dr_bw = _dr(eta[bi], phi[bi], eta_w, phi_w)
    feats = [invariant_mass_sq(top), invariant_mass_sq(w), torch.minimum(m2_bq1, m2_bq2),
             torch.maximum(m2_bq1, m2_bq2), pt_top, dr_qq, dr_bw]
    if idx.size(1) == 4:
        li = idx[:, 3]
        eta_t, phi_t = _eta_phi(top)
        feats += [invariant_mass_sq(w + p4[li]), invariant_mass_sq(p4[bi] + p4[li]),
                  _dr(eta[li], phi[li], eta_t, phi_t),
                  torch.sqrt(p4[li, 1] ** 2 + p4[li, 2] ** 2)]
    if lep is not None:
        pl = p4[lep]
        feats += [invariant_mass_sq(p4[bi] + pl), _dr(eta[bi], phi[bi], eta[lep], phi[lep])]
        if idx.size(1) == 4:
            li = idx[:, 3]
            bl = p4[li] + pl
            feats += [invariant_mass_sq(bl), _dr(eta[li], phi[li], eta[lep], phi[lep])]
            if met is not None:  # mT^2 = (E_T(b l) + |pT_miss|)^2 - |pT(b l) + pT_miss|^2
                nu = p4[met]
                et_bl = torch.sqrt(invariant_mass_sq(bl).clamp_min(0) + _pt(bl) ** 2)
                pxy = bl[:, 1:3] + nu[:, 1:3]
                feats.append((et_bl + _pt(nu)) ** 2 - (pxy ** 2).sum(1))
    if others is not None:
        ok = others >= 0
        o = others.clamp_min(0)
        eo, po = eta[o], phi[o]                                                    # [R, M]
        far = torch.full_like(eo, 1e3)
        d_w = torch.minimum(_dr(eo, po, eta[qi, None], phi[qi, None]), _dr(eo, po, eta[qk, None], phi[qk, None]))
        d_w, k_w = torch.where(ok, d_w, far).min(1)
        d_b, k_b = torch.where(ok, _dr(eo, po, eta[bi, None], phi[bi, None]), far).min(1)
        has = ok.any(1, keepdim=True).float()  # no other jet: it adds a zero four-vector, not node 0's
        p_kw = p4[o.gather(1, k_w[:, None])[:, 0]] * has
        p_kb = p4[o.gather(1, k_b[:, None])[:, 0]] * has
        feats += [d_w, invariant_mass_sq(w + p_kw), invariant_mass_sq(top + p_kw),
                  d_b, invariant_mass_sq(top + p_kb)]
    return torch.stack([torch.log(f.clamp_min(EPS)) for f in feats], dim=1)


class TripletHead(nn.Module):
    """s(b, q, q'[, l]) = MLP([u_b, u_q + u_q', u_q * u_q', u_b * (u_q + u_q')
                              (, u_l, u_l * u_b, u_l * (u_q + u_q')), physics])

    u_b / u_q / u_l are role-specific projections of the backbone output; sums and products
    make the score invariant to swapping the two W jets. With n_pair > 0 the candidate's learned
    pair states (model.pair_update; already symmetrised by the caller) are appended after a LayerNorm.
    """

    def __init__(self, in_dim: int, hidden: int, head_hidden: list[int], n_phys: int,
                 act: str, norm: str, dropout: float, with_b_lep: bool = False, n_pair: int = 0):
        super().__init__()
        self.with_b_lep = with_b_lep
        self.proj_b = nn.Linear(in_dim, hidden)
        self.proj_q = nn.Linear(in_dim, hidden)
        self.proj_l = nn.Linear(in_dim, hidden) if with_b_lep else None
        self.pair_norm = nn.LayerNorm(n_pair) if n_pair else None
        n_parts = 7 if with_b_lep else 4
        self.mlp = MLP([n_parts * hidden + n_phys + n_pair, *head_hidden, 1], act=act, norm=mlp_norm(norm),
                       dropout=dropout)

    def forward(self, h: torch.Tensor, idx: torch.Tensor, phys: torch.Tensor | None,
                pair: torch.Tensor | None = None) -> torch.Tensor:
        ub, uq = self.proj_b(h), self.proj_q(h)
        b, q1, q2 = ub[idx[:, 0]], uq[idx[:, 1]], uq[idx[:, 2]]
        qs = q1 + q2
        parts = [b, qs, q1 * q2, b * qs]
        if self.proj_l is not None:
            lv = self.proj_l(h)[idx[:, 3]]
            parts += [lv, lv * b, lv * qs]
        if phys is not None:
            parts.append(phys.to(b.dtype))
        if self.pair_norm is not None:
            parts.append(self.pair_norm(pair.to(b.dtype)))
        return self.mlp(torch.cat(parts, dim=-1)).squeeze(-1)


class FastQuadHead(nn.Module):
    """Cheap first stage over every (b, q, q', b_lep) (task.triplet.two_stage_top_k): small role embeddings of the
    jets and the candidate's physics features into a small MLP, about 56 inputs per candidate instead of the joint
    head's ~800. It only has to rank the true assignment into the top k; the joint head rescoring those k decides.
    s = MLP([e_b, e_q + e_q', e_q * e_q', e_l, e_l * e_b, physics]), symmetric under q <-> q'.
    """

    def __init__(self, in_dim: int, n_phys: int, act: str, norm: str, dim: int = 8, hidden: int = 32):
        super().__init__()
        self.proj = nn.Linear(in_dim, 3 * dim)
        self.mlp = MLP([5 * dim + n_phys, hidden, 1], act=act, norm=mlp_norm(norm))

    def forward(self, h: torch.Tensor, idx: torch.Tensor, phys: torch.Tensor | None,
                pair: torch.Tensor | None = None) -> torch.Tensor:
        eb, eq, el = self.proj(h).chunk(3, dim=-1)
        b, q1, q2, lv = eb[idx[:, 0]], eq[idx[:, 1]], eq[idx[:, 2]], el[idx[:, 3]]
        qs = q1 + q2
        parts = [b, qs, q1 * q2, lv, lv * b]
        if phys is not None:
            parts.append(phys.to(b.dtype))
        return self.mlp(torch.cat(parts, dim=-1)).squeeze(-1)


class HyperedgeFeedback(nn.Module):
    """Soft triplet context sent back to the jets in the middle of message passing (refine).

    A first triplet head gives P(c) for every candidate c of an event. Every jet then receives
        m_i = sum_{c: i is the b of c}  P(c) * psi_b(c)  +  sum_{c: i is a q of c}  P(c) * psi_q(c)
    plus its marginals P(i is the b) and P(i is a W jet), and h_i += MLP([m_b, m_q, P_b, P_q]).
    The weights are probabilities (differentiable), not a hard argmax, so the "graph" of
    hyperedges changes with every forward pass while gradients still flow through it.
    Jets can thus see that they (or their rivals) are claimed by a top-like triplet before
    the final head decides.

    With the quadruplet head (with_b_lep) the leptonic b is a third role, so all four roles are fed
    back together: jets also receive m_l = sum_{c: i is the b_lep of c} P(c) * psi_l(c) and
    P(i is b_lep), i.e. h_i += MLP([m_b, m_q, m_l, P_b, P_q, P_l]).
    """

    def __init__(self, dim: int, hidden: int, n_phys: int, act: str, norm: str, dropout: float,
                 with_b_lep: bool = False):
        super().__init__()
        self.proj_b = nn.Linear(dim, hidden)
        self.proj_q = nn.Linear(dim, hidden)
        self.proj_l = nn.Linear(dim, hidden) if with_b_lep else None
        n_parts, n_roles = (7, 3) if with_b_lep else (4, 2)
        self.psi = MLP([n_parts * hidden + n_phys, hidden, n_roles * hidden], act=act, norm=mlp_norm(norm),
                       dropout=dropout)
        self.out = MLP([n_roles * hidden + n_roles, dim, dim], act=act, norm=mlp_norm(norm), dropout=dropout)
        self.hidden = hidden

    def forward(self, h: torch.Tensor, idx: torch.Tensor, phys: torch.Tensor | None,
                prob: torch.Tensor) -> torch.Tensor:
        ub, uq = self.proj_b(h), self.proj_q(h)
        b, q1, q2 = ub[idx[:, 0]], uq[idx[:, 1]], uq[idx[:, 2]]
        qs = q1 + q2
        parts = [b, qs, q1 * q2, b * qs]
        if self.proj_l is not None:
            lv = self.proj_l(h)[idx[:, 3]]
            parts += [lv, lv * b, lv * qs]
        if phys is not None:
            parts.append(phys.to(b.dtype))
        psi = (self.psi(torch.cat(parts, dim=-1)) * prob.to(b.dtype)[:, None]).split(self.hidden, -1)
        N, H = h.size(0), self.hidden
        p = prob.to(h.dtype)
        msgs = [h.new_zeros(N, H).index_add_(0, idx[:, 0], psi[0]),
                h.new_zeros(N, H).index_add_(0, idx[:, 1], psi[1]).index_add_(0, idx[:, 2], psi[1])]
        marg = [h.new_zeros(N).index_add_(0, idx[:, 0], p),
                h.new_zeros(N).index_add_(0, idx[:, 1], p).index_add_(0, idx[:, 2], p)]
        if self.proj_l is not None:
            msgs.append(h.new_zeros(N, H).index_add_(0, idx[:, 3], psi[2]))
            marg.append(h.new_zeros(N).index_add_(0, idx[:, 3], p))
        return h + self.out(torch.cat(msgs + [torch.stack(marg, dim=1)], dim=-1))
