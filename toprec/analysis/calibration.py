"""Reproduce the confidence bins from the official test predictions and supplied test labels."""

import argparse
import csv
from pathlib import Path
import json
import hashlib
import h5py
import numpy as np
from ..metrics import TARGET_PATHS, keys, sorted_keys, align, hits, legal

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--hdf5", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
here = args.out
here.mkdir(exist_ok=False, parents=True)
test = Path(__file__).resolve().parents[2] / "results/test"
meta = json.loads((test / "scores.json").read_text())
pred_file, labels = test / "mixed.npz", args.hdf5


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


assert digest(pred_file) == meta["files"]["mixed"]["file_sha256"]
assert digest(labels) == meta["release_file_sha256"]
with h5py.File(labels, "r") as f:
    keys_test = keys(f["META/source_uuid"][:], f["META/source_entry"][:])
    truth = np.column_stack([f["TARGETS/" + v][:] for v in TARGET_PATHS])
    mask = f["INPUTS/Jets/MASK"][:]
assert len(keys_test) == meta["rows"] == 100_000 and meta["split"] == "test"
assert (
    hashlib.sha256(sorted_keys(keys_test)[1].astype("<u8").tobytes()).hexdigest()
    == meta["sorted_keys_sha256"]
)
assert legal(truth, mask).all()
with np.load(pred_file, allow_pickle=False) as z:
    order, why = align(z, keys_test)
    assert why == "verified UUID and source entry"
    pred = z["pred"][order]
    logs = z["log_probability"][order].astype("f8")
    assert logs.shape == (len(keys_test), 2) and (logs[:, 0] >= logs[:, 1]).all()
    p = np.exp(logs[:, 0])
assert (np.isfinite(p) & (p > 0) & (p <= 1.0)).all()
valid, outcome = hits(pred, truth, mask)
y = outcome["full_assignment"]
assert (
    valid.all()
    and y.sum()
    == meta["cohorts"]["all"]["reference_scores"]["all"]["full_assignment"]["first_correct"]
    == 84649
)
assert np.array_equal(y, ((pred == truth).all(1) | (pred == truth[:, [0, 2, 1, 3]]).all(1)))
# Mirror the definition in Section S2. Rightmost edge inclusive.
edges = np.linspace(0, 1, 16)


def ece(pp, yy):
    idx = np.clip(np.digitize(pp, edges) - 1, 0, 14)
    n = np.bincount(idx, minlength=15)
    count_correct = np.bincount(idx, weights=yy, minlength=15)
    sum_p = np.bincount(idx, weights=pp, minlength=15)
    gap = np.abs(count_correct - sum_p).sum() / len(pp)
    check = sum(
        abs((pp[sel] - yy[sel]).sum())
        for i in range(15)
        for sel in [(pp >= edges[i]) & ((pp < edges[i + 1]) | (i == 14))]
    ) / len(pp)
    assert abs(gap - check) < 1e-12
    return gap, idx, n, count_correct, sum_p


gap, idx, n, nc, sump = ece(p, y)
sel = p > 0.90
data = dict(
    sample="test",
    model="frozen mixed",
    n=len(p),
    correct=int(y.sum()),
    accuracy=y.mean(),
    mean_probability=p.mean(),
    ece=gap,
    bins=15,
    cut="p_max > 0.90",
    kept=int(sel.sum()),
    kept_correct=int(y[sel].sum()),
    retention=sel.mean(),
    purity=y[sel].mean(),
    kept_mean_probability=p[sel].mean(),
    closest_to_edge=float(np.min(abs(p - 0.9))),
    smallest_bin_edge_distance=float(np.min(np.abs(p[:, None] - edges[None, 1:-1]))),
)
print(data)
sources, groups = np.unique(keys_test[:, :4], axis=0, return_inverse=True)
ng = len(sources)
data["sources"] = ng
print(ng, "files")
weights = np.random.default_rng(meta["interval"]["seed"]).multinomial(
    ng, np.ones(ng) / ng, size=meta["interval"]["bootstrap_draws"]
)
x = np.divide(sump, n, out=np.full(15, np.nan), where=n > 0)
a = np.divide(nc, n, out=np.full(15, np.nan), where=n > 0)
with (here / "bins.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "low",
            "high",
            "events",
            "correct",
            "mean_confidence",
            "accuracy",
            "accuracy_lo",
            "accuracy_hi",
            "n_sources",
        ]
    )
    for i in range(15):
        group = groups.ravel()[idx == i]
        totals = np.bincount(group, minlength=ng)
        wins = np.bincount(group, weights=y[idx == i], minlength=ng)
        total_boot = weights @ totals
        wins_boot = weights @ wins
        ok = total_boot > 0
        lo, hi = np.quantile(wins_boot[ok] / total_boot[ok], [0.025, 0.975]) if ok.any() else (np.nan, np.nan)
        row = [edges[i], edges[i + 1], n[i], int(nc[i]), x[i], a[i], lo, hi, np.count_nonzero(totals)]
        w.writerow(row)
        print(i, *[round(float(t), 5) for t in row[2:]])
data["interval"] = meta["interval"]
(here / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
