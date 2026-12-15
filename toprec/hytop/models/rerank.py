"""Second-stage reranker of full-event hypotheses (task.triplet.rerank).

The triplet head ranks every (b, {q, q'}) candidate. When it is wrong the truth is usually its
2nd or 3rd choice (200k lepton model: top-1 82%, top-3 96%), so a reranker looks again at the
best k candidates as complete events:

    hypothesis i = (b_had, q, q') of the i-th best triplet
                   + b_lep = the jet with the highest p(b_lep) among the remaining jets
                     (or the candidate's own b_lep for the quadruplet head)
                   + the lepton and MET (if they are nodes)

and scores them with information the triplet head does not use directly:
    * leptonic top: neutrino p_z from the W-mass constraint (two solutions) -> m(b_lep l nu),
      m(b_lep l), dR(b_lep, l), mT(b_lep l MET), whether the p_z solution was complex,
    * charge correlation: q_lepton * Q(b_had jet), q_lepton * Q(b_lep jet)   (t -> W+ b),
    * consistency of the two tops: log(m^2_had / m^2_lep),
    * how sure the per-jet head is about b_lep, and the base log-probability of the triplet.

Each hypothesis becomes a token; a small transformer lets the k tokens of an event attend to
each other (compare hypotheses), and a linear layer gives score = base log-prob + correction.
The correction layer starts at zero, so the reranker begins exactly at the triplet head's
ranking. Trained with cross-entropy over the k hypotheses (events whose truth is not in the
top k are ignored).
"""
from __future__ import annotations

import torch
from torch import nn

from .graph_builder import EPS, decode_kinematics, four_vectors, invariant_mass_sq, wrap_phi
from .layers import MLP, mlp_norm
from .triplet import NEG

M_W, M_TOP = 80.4, 172.5


def rerank_feature_names(lepton: bool, met: bool, charge: bool) -> list[str]:
    names = ["log_p_blep"]
    if lepton:
        names += ["log_m2_blep_lep", "log_dr_blep_lep"]
        if met:
            names += ["log_mt2_blep_lep_met", "log_m2_toplep_best", "log_m2_toplep_minpz",
                      "nu_pz_complex", "log_m2had_over_m2lep"]
        if charge:
            names += ["qlep_x_qbhad", "qlep_x_qblep"]
    return names


def neutrino_pz(lep: torch.Tensor, nu_t: torch.Tensor):
    """Both p_z solutions of (l + nu)^2 = m_W^2 for a massless lepton.

    lep: [R, 4] (E, px, py, pz), nu_t: [R, 4] MET four-vector (only px, py used).
    Complex solutions (discriminant < 0) are replaced by their real part. Returns pz1, pz2, complex.
    """
    ptl2 = (lep[:, 1] ** 2 + lep[:, 2] ** 2).clamp_min(EPS)
    ptn2 = nu_t[:, 1] ** 2 + nu_t[:, 2] ** 2
    mu = 0.5 * M_W ** 2 + lep[:, 1] * nu_t[:, 1] + lep[:, 2] * nu_t[:, 2]
    el2 = ptl2 + lep[:, 3] ** 2
    a = mu * lep[:, 3] / ptl2
    disc = a ** 2 - (el2 * ptn2 - mu ** 2) / ptl2
    root = torch.sqrt(disc.clamp_min(0))
    return a + root, a - root, disc < 0


def _with_pz(nu_t: torch.Tensor, pz: torch.Tensor) -> torch.Tensor:
    e = torch.sqrt(nu_t[:, 1] ** 2 + nu_t[:, 2] ** 2 + pz ** 2)
    return torch.stack([e, nu_t[:, 1], nu_t[:, 2], pz], dim=1)


def rerank_features(x_raw: torch.Tensor, kin: dict, hyp: torch.Tensor, p_blep: torch.Tensor,
                    lep: torch.Tensor | None, met: torch.Tensor | None,
                    charge_col: int | None, jet_charge_col: int | None) -> torch.Tensor:
    """Raw (unnormalised) features of every hypothesis. hyp [R, 4] global (b, q, q', b_lep)."""
    log = lambda t: torch.log(t.clamp_min(EPS))  # noqa: E731
    feats = [log(p_blep)]
    if lep is not None:
        _, eta, phi, _, _ = decode_kinematics(x_raw, kin)
        p4 = four_vectors(x_raw, kin).float()
        bh, li = hyp[:, 0], hyp[:, 3]
        pl, pb = p4[lep], p4[li]
        bl = pb + pl
        feats += [log(invariant_mass_sq(bl)),
                  log(torch.sqrt((eta[li] - eta[lep]) ** 2 + wrap_phi(phi[li] - phi[lep]) ** 2))]
        if met is not None:
            nu_t = p4[met]
            et_bl = torch.sqrt(invariant_mass_sq(bl).clamp_min(0) + bl[:, 1] ** 2 + bl[:, 2] ** 2)
            pt_nu = torch.sqrt(nu_t[:, 1] ** 2 + nu_t[:, 2] ** 2)
            mt2 = (et_bl + pt_nu) ** 2 - (bl[:, 1] + nu_t[:, 1]) ** 2 - (bl[:, 2] + nu_t[:, 2]) ** 2
            pz1, pz2, cplx = neutrino_pz(pl, nu_t)
            m2a = invariant_mass_sq(bl + _with_pz(nu_t, pz1))
            m2b = invariant_mass_sq(bl + _with_pz(nu_t, pz2))
            ma, mb = torch.sqrt(m2a.clamp_min(0)), torch.sqrt(m2b.clamp_min(0))
            best = torch.where((ma - M_TOP).abs() <= (mb - M_TOP).abs(), m2a, m2b)
            minpz = torch.where(pz1.abs() <= pz2.abs(), m2a, m2b)
            m2_had = invariant_mass_sq(p4[hyp[:, 0]] + p4[hyp[:, 1]] + p4[hyp[:, 2]])
            feats += [log(mt2), log(best), log(minpz), cplx.float(), log(m2_had) - log(best)]
        if charge_col is not None and jet_charge_col is not None:
            ql = torch.nan_to_num(x_raw[lep, charge_col].float())
            feats += [ql * torch.nan_to_num(x_raw[bh, jet_charge_col].float()),
                      ql * torch.nan_to_num(x_raw[li, jet_charge_col].float())]
    return torch.stack(feats, dim=1)


class RerankHead(nn.Module):
    """Scores the top-k hypotheses of every event jointly (tokens + transformer encoder)."""

    def __init__(self, dim: int, hidden: int, n_feat: int, layers: int, heads: int, act: str,
                 norm: str, dropout: float, lepton: bool, met: bool):
        super().__init__()
        self.proj_b, self.proj_q, self.proj_l = (nn.Linear(dim, hidden) for _ in range(3))
        self.proj_lep = nn.Linear(dim, hidden) if lepton else None
        self.proj_met = nn.Linear(dim, hidden) if met else None
        n_parts = 6 + (2 if lepton else 0) + (1 if met else 0)
        self.token = MLP([n_parts * hidden + n_feat + 1, hidden, hidden], act=act, norm=mlp_norm(norm),
                         dropout=dropout)
        layer = nn.TransformerEncoderLayer(hidden, heads, 2 * hidden, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.score = nn.Linear(hidden, 1, bias=False)  # a common bias would cancel in the softmax
        nn.init.zeros_(self.score.weight)               # start exactly at the base ranking

    def forward(self, h: torch.Tensor, hyp: torch.Tensor, lep: torch.Tensor | None,
                met: torch.Tensor | None, feats: torch.Tensor, base: torch.Tensor,
                valid: torch.Tensor) -> torch.Tensor:
        """hyp [B, k, 4] global nodes (b, q, q', b_lep); lep/met [B]; feats [B, k, F];
        base [B, k] base log-probabilities; valid [B, k]. Returns scores [B, k] (NEG = no slot)."""
        B, k, _ = hyp.shape
        b, q1, q2, l = (h[hyp[..., i]] for i in range(4))
        ub, ul = self.proj_b(b), self.proj_l(l)
        uq1, uq2 = self.proj_q(q1), self.proj_q(q2)
        qs = uq1 + uq2
        parts = [ub, qs, uq1 * uq2, ub * qs, ul, ul * ub]
        if self.proj_lep is not None:
            ulep = self.proj_lep(h[lep])[:, None].expand(B, k, -1)
            parts += [ulep, ulep * ul]
        if self.proj_met is not None:
            parts.append(self.proj_met(h[met])[:, None].expand(B, k, -1))
        tok = self.token(torch.cat(parts + [feats.to(ub.dtype), base[..., None].to(ub.dtype)], dim=-1))
        pad = ~valid
        pad[:, 0] = False  # an event without any slot would make attention NaN; it is masked below
        z = self.encoder(tok, src_key_padding_mask=pad)
        s = base.float() + self.score(z).squeeze(-1).float()
        return s.masked_fill(~valid, NEG)
