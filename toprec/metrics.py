"""Assignment validity, physical-key alignment and paired source-file bootstrap."""

from hashlib import sha256
import h5py
import numpy as np
from .loader import assignment_accuracy, TARGET_PATHS

N = 60000
SEED = 20261211
DRAWS = 20000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def keys(uuid, entry):
    require(uuid.shape == (len(entry), 4) and entry.ndim == 1, "Invalid key dimensions")
    require(uuid.dtype.kind in "iu" and entry.dtype.kind in "iu", "Keys must be integral")
    require(np.all(uuid >= 0) and np.all(entry >= 0), "Negative event key")
    return np.column_stack((uuid.astype("<u8"), entry.astype("<u8")))


def sorted_keys(k):
    perm = np.lexsort(k.T[::-1])
    sk = k[perm]
    require(np.all(np.any(sk[1:] != sk[:-1], axis=1)), "Duplicate physical event")
    return perm, sk


def read_open(shard):
    with h5py.File(shard, "r") as f:
        mask = f["INPUTS/Jets/MASK"][:]
        truth = np.column_stack([f["TARGETS/" + key][:] for key in TARGET_PATHS])
        uuid = f["META/source_uuid"][:]
        entry = f["META/source_entry"][:]
    require(mask.shape == (N, 10) and mask.dtype == bool, "Unexpected validation mask")
    require(truth.shape == (N, 4) and len(uuid) == len(entry) == N, "Unexpected event count")
    k = keys(uuid, entry)
    _, ordered = sorted_keys(k)
    digest = sha256(ordered.astype("<u8", copy=False).tobytes()).hexdigest()
    require(
        digest == "ecadf2ebfdf8fc3e39173bafc8663bb1cca09fbd99caa8b44e82ed2f44f2cde6",
        "Open physical roster differs",
    )
    require(np.all((mask.sum(1) >= 4) & (mask.sum(1) <= 10)), "Unexpected jet count")
    require(legal(truth, mask).all(), "Invalid release truth")
    return k, mask, truth, digest


def legal(p, mask):
    require(p.shape == (len(mask), 4) and p.dtype.kind in "iu", "Invalid assignment shape or type")
    real = np.take_along_axis(mask, p.clip(0, mask.shape[1] - 1).astype(np.intp), axis=1)
    return ((p >= 0) & (p < mask.shape[1]) & real).all(1) & np.all(
        np.diff(np.sort(p.astype("i8"), axis=1), axis=1) != 0, axis=1
    )


def canonical(p):
    c = p.copy()
    c[:, 1:3] = np.sort(c[:, 1:3], axis=1)
    return c


def hits(p, t, mask):
    valid = legal(p, mask)
    h, q1, q2, l = (canonical(p) == canonical(t)).T
    w = valid & q1 & q2
    out = dict(
        full_assignment=w & h & l, W_pair=w, hadronic_b=valid & h, leptonic_b=valid & l, hadronic_top=w & h
    )
    pkg = assignment_accuracy(p, t, mask)
    require(pkg == assignment_accuracy(p[:, [0, 2, 1, 3]], t, mask), "W swap changes score")
    for k, v in pkg.items():
        require(v == out[k].mean(), f"{k} differs from package scorer")
    return valid, out


def align(z, k):
    idcols = ["source_uuid" in z, "source_entry" in z]
    require(idcols[0] == idcols[1], "Only one component of event identity present")
    if not idcols[0]:
        raise ValueError("Missing UUID and source entry")
    zk = keys(z["source_uuid"], z["source_entry"])
    order, sk = sorted_keys(k)
    zorder, zsk = sorted_keys(zk)
    require(np.array_equal(sk, zsk), "Prediction physical roster differs")
    take = np.empty(len(order), dtype=np.intp)
    take[order] = zorder
    return take, "verified UUID and source entry"


def read_prediction(path, k, t, mask):
    with np.load(path, allow_pickle=False) as z:
        require(len(z["pred"]) == len(k), "Prediction row count differs")
        order, identity = align(z, k)
        p = z["pred"][order]
        valid, outcome = hits(p, t, mask)
        invalid = int((~valid).sum())
        out = {
            "path": str(path),
            "file_sha256": sha256(path.read_bytes()).hexdigest(),
            "identity": identity,
            "invalid_winners": invalid,
        }
        if "runner_up" in z:
            runner = z["runner_up"][order]
            runner_valid, r = hits(runner, t, mask)
            require(runner_valid.all(), "Illegal runner-up")
            require(np.any(canonical(p) != canonical(runner), axis=1).all(), "Repeated top-two candidate")
            outcome["truth_in_top_two"] = outcome["full_assignment"] | r["full_assignment"]
        if "log_probability" in z:
            s = z["log_probability"][order]
            require(
                s.shape == (len(k), 2)
                and np.isfinite(s).all()
                and np.all(s[:, 0] >= s[:, 1])
                and (s <= 1e-6).all()
                and np.all(np.exp(s.astype(float)).sum(1) <= 1.00001),
                "Invalid top-two log probabilities",
            )
    return out, outcome


def summarize(k, mask, a, b=None):
    src, group = np.unique(k[:, :4], axis=0, return_inverse=True)
    group = group.ravel()
    g = len(src)
    weights = np.random.default_rng(SEED).multinomial(g, np.ones(g) / g, size=DRAWS)
    njet = mask.sum(1)
    result = {}
    for name, sel in {
        "all": np.ones(len(k), bool),
        "four": njet == 4,
        "five": njet == 5,
        "six_plus": njet >= 6,
        "extra": njet >= 5,
    }.items():
        if not sel.any():
            continue
        counts = np.bincount(group[sel], minlength=g)
        den = weights @ counts
        record = {"n": int(sel.sum())}
        for metric, first in a.items():

            def measure(v):
                total = np.bincount(group[sel], weights=v[sel], minlength=g)
                # Ignore empty draws for sparse toy strata.
                reps = (np.einsum("ij,j->i", weights, total)[den > 0] / den[den > 0]) * 100
                return {
                    "percent": float(100 * v[sel].mean()),
                    "interval_percent": np.percentile(reps, [2.5, 97.5]).tolist(),
                }

            row = {"first_correct": int(first[sel].sum()), "first": measure(first)}
            if b is not None and metric in b:
                second = b[metric]
                d = second.astype(int) - first.astype(int)
                delta = measure(d)
                row.update(
                    second_correct=int(second[sel].sum()),
                    second=measure(second),
                    fixed=int((d[sel] > 0).sum()),
                    spoiled=int((d[sel] < 0).sum()),
                    delta_pp=delta["percent"],
                    interval_pp=delta["interval_percent"],
                )
            record[metric] = row
        result[name] = record
    return result
