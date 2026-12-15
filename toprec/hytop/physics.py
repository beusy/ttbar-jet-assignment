"""Physics-level evaluation of jet-parton assignment (node task).

From per-jet class probabilities a hadronic-top triplet is chosen greedily:
    b_had = argmax_j p(b_had)
    W     = two highest p(q_W) among the remaining jets
    b_lep = argmax p(b_lep) among the jets still left (optional)
and compared with the truth assignment; invariant masses are reconstructed.
"""
from __future__ import annotations

import numpy as np


def four_vectors_np(x: np.ndarray, kin: dict) -> np.ndarray:
    """(E, px, py, pz) in float64; mirrors models.graph_builder.decode_kinematics."""
    def col(i: int) -> np.ndarray:
        return np.nan_to_num(x[:, i].astype(np.float64))

    pt = col(kin["pt"])
    pt = np.clip(np.expm1(pt) if kin.get("pt_expm1") else pt, 0, None)
    eta = np.clip(col(kin["eta"]), -10, 10)
    phi = col(kin["phi"]) if "phi" in kin else np.arctan2(col(kin["sin_phi"]), col(kin["cos_phi"]))
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    if "mass" in kin:
        m = col(kin["mass"])
        m = np.clip(np.expm1(m) if kin.get("mass_expm1") else m, 0, None)
        e = np.sqrt(px**2 + py**2 + pz**2 + m**2)
    else:
        e = col(kin["energy"])
        e = np.expm1(e) if kin.get("energy_expm1") else e
    return np.stack([e, px, py, pz], axis=-1)


def _mass(p4: np.ndarray) -> np.ndarray:
    m2 = p4[..., 0] ** 2 - (p4[..., 1:] ** 2).sum(-1)
    return np.sqrt(np.clip(m2, 0, None))


def reconstruct(probs: np.ndarray, y: np.ndarray, x, ptr: np.ndarray, kin: dict[str, int],
                b_cls: int, q_cls: int, blep_cls: int | None = None, chunk: int = 200_000,
                triplet: np.ndarray | None = None, jet_mask: np.ndarray | None = None) -> dict:
    """Assign jets per event and compare with the truth.

    Hadronic top: greedy from the per-jet probabilities, or, if `triplet` ([G, 3] local
    (b, q, q') per event from the triplet head, -1 = none) is given, the head's choice.
    Leptonic b: highest p(b_lep) among the remaining jets, or the head's choice if `triplet`
    has a 4th column (quadruplet head, task.triplet.with_b_lep).
    jet_mask: bool per node, False for non-jet nodes (lepton, MET) that can never be assigned.
    """
    G = len(ptr) - 1
    nan = np.full(G, np.nan)
    res = {k: nan.copy() for k in ("m_top_pred", "m_w_pred", "m_top_true", "m_w_true")}
    res.update({k: np.zeros(G, bool) for k in ("has3", "matchable", "w_correct", "top_correct",
                                               "blep_matchable", "blep_correct")})

    for g0 in range(0, G, chunk):
        g1 = min(g0 + chunk, G)
        n0, n1 = int(ptr[g0]), int(ptr[g1])
        sizes = np.diff(ptr[g0: g1 + 1])
        B, M = g1 - g0, int(sizes.max())
        if M < 3:
            continue
        bidx = np.repeat(np.arange(B), sizes)
        local = np.arange(n1 - n0) - np.repeat(ptr[g0:g1] - n0, sizes)
        rows = np.arange(B)

        valid = np.zeros((B, M), bool)
        valid[bidx, local] = True
        P = np.full((B, M, probs.shape[1]), -np.inf)
        P[bidx, local] = probs[n0:n1]
        if jet_mask is not None:  # lepton / MET nodes: never chosen; jets come first in every event
            jm = np.asarray(jet_mask[n0:n1], bool)
            P[bidx[~jm], local[~jm]] = -np.inf
            sizes = np.bincount(bidx[jm], minlength=B)
        Y = np.full((B, M), -2, np.int64)
        Y[bidx, local] = y[n0:n1]
        p4 = np.zeros((B, M, 4))
        p4[bidx, local] = four_vectors_np(np.asarray(x[n0:n1]), kin)

        has3 = sizes >= 3
        if triplet is not None:  # ---------------- triplet-head prediction
            T = np.asarray(triplet[g0:g1], np.int64)
            has3 = has3 & (T >= 0).all(1)
            T = np.where(has3[:, None], T, np.minimum(np.arange(T.shape[1]), M - 1))  # placeholder; has3=False excludes it
            ib, iq = T[:, 0], np.sort(T[:, 1:3], axis=1)
        else:  # ---------------- greedy prediction
            ib = P[..., b_cls].argmax(1)
            pq = P[..., q_cls].copy()
            pq[rows, ib] = -np.inf
            iq = np.argsort(-pq, axis=1, kind="stable")[:, :2]
        w_pred = p4[rows, iq[:, 0]] + p4[rows, iq[:, 1]]
        top_pred = w_pred + p4[rows, ib]

        # ---------------- truth
        is_b, is_q = Y == b_cls, Y == q_cls
        matchable = (is_b.sum(1) == 1) & (is_q.sum(1) == 2)
        tb = is_b.argmax(1)
        tq = np.argsort(~is_q, axis=1, kind="stable")[:, :2]
        w_true = p4[rows, tq[:, 0]] + p4[rows, tq[:, 1]]
        top_true = w_true + p4[rows, tb]
        w_ok = matchable & has3 & (np.sort(iq, 1) == np.sort(tq, 1)).all(1)  # q1/q2 swap-invariant
        correct = w_ok & (ib == tb)

        s = slice(g0, g1)
        res["has3"][s] = has3
        res["matchable"][s] = matchable
        res["w_correct"][s] = w_ok
        res["top_correct"][s] = correct
        res["m_top_pred"][s] = np.where(has3, _mass(top_pred), np.nan)
        res["m_w_pred"][s] = np.where(has3, _mass(w_pred), np.nan)
        res["m_top_true"][s] = np.where(matchable, _mass(top_true), np.nan)
        res["m_w_true"][s] = np.where(matchable, _mass(w_true), np.nan)

        if blep_cls is not None:
            pl = P[..., blep_cls].copy()
            pl[rows, ib] = -np.inf
            pl[rows, iq[:, 0]] = -np.inf
            pl[rows, iq[:, 1]] = -np.inf
            il = pl.argmax(1)
            if triplet is not None and T.shape[1] == 4:
                il = T[:, 3]
            is_l = Y == blep_cls
            lm = (is_l.sum(1) == 1) & (sizes >= 4)
            res["blep_matchable"][s] = lm
            res["blep_correct"][s] = lm & (il == is_l.argmax(1))

    def frac(num, den):
        return float(num.sum() / den.sum()) if den.sum() else float("nan")

    both = res["matchable"] & res["blep_matchable"]
    summary = {
        "events": int(G),
        "fully_matched_hadronic_top_fraction": frac(res["matchable"], np.ones(G, bool)),
        # same definitions as tools/prototype_loader.assignment_accuracy (W_pair / hadronic_top /
        # full_assignment); the greedy choice always yields four distinct real jets
        "w_pair_efficiency": frac(res["w_correct"], res["matchable"]),
        "hadronic_top_efficiency": frac(res["top_correct"], res["matchable"]),
        "leptonic_b_efficiency": frac(res["blep_correct"], res["blep_matchable"]),
        "full_event_efficiency": frac(res["top_correct"] & res["blep_correct"], both),
        "m_top_pred_median_correct": float(np.nanmedian(res["m_top_pred"][res["top_correct"]]))
        if res["top_correct"].any() else float("nan"),
    }
    return {"arrays": res, "summary": summary}
