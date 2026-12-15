"""Study signed W-pair charge on the 60,000 checkpoint-selection events."""

from pathlib import Path
import argparse
import json
import h5py
import numpy as np
from ..metrics import align, read_open, hits

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--hdf5", required=True, type=Path)
p.add_argument(
    "--predictions", type=Path, default=Path(__file__).resolve().parents[2] / "results/selection/mixed.npz"
)
p.add_argument("--out", required=True, type=Path)
args = p.parse_args()
key, mask, target, digest = read_open(args.hdf5)
n = len(key)
with h5py.File(args.hdf5, "r") as h:
    assert np.all(h["VALIDITY/Jets/Qk05"][:][mask])
    q = h["INPUTS/Jets/Qk05"][:].astype(float) * h["PHYSICS/Lepton/charge"][:].astype(float)[:, None]
idx = np.arange(n)
nj = mask.sum(axis=1)
with np.load(args.predictions, allow_pickle=False) as z:
    order, _ = align(z, key)
    best = z["pred"][order]
    conf = np.exp(z["log_probability"][order, 0])
    m = z["w_membership"][order]
    assert m.shape == mask.shape and (m[~mask] == 0).all() and (m >= 0).all() and (m <= 1 + 1e-8).all()
    np.testing.assert_allclose(m.sum(axis=1), 2.0)
    weighted = (m * q).sum(axis=1)
assert not (conf == 0.9).any()
passed = conf >= 0.90
valid, correct = hits(best, target, mask)
assert valid.all()
pair = correct["W_pair"]


def pair_charge(a):
    return q[idx, a[:, 1]] + q[idx, a[:, 2]]


matched, hard = pair_charge(target), pair_charge(best)
src, g = np.unique(key[:, :4], axis=0, return_inverse=True)
g = g.ravel()
assert len(src) == 39
draw = np.random.default_rng(20261212).multinomial(39, np.full(39, 1 / 39), size=20000)


def mean(x, sel):
    total = np.bincount(g[sel], weights=x[sel], minlength=39)
    count = np.bincount(g[sel], minlength=39)
    return np.r_[x[sel].mean(), (draw @ total) / (draw @ count)]


def summary(boot):
    return [float(boot[0]), *map(float, np.percentile(boot[1:], [2.5, 97.5]))]


allrows = nj > 0
rec = {
    "n": n,
    "key_sha256": digest,
    "bootstrap": dict(
        source_files=39,
        replicates=20000,
        seed=20261212,
        format="point estimate, 2.5 and 97.5 percentiles of paired file bootstrap draws, fixed models",
    ),
    "selection": {},
    "errors": {},
    "efficiency": [],
}
for name, sel in [("all", allrows), ("high", passed)]:
    item = rec["selection"][name] = dict(
        events=int(sel.sum()),
        correct_pairs=int(pair[sel].sum()),
        purity=summary(mean(pair, sel)),
        matched_mean=summary(mean(matched, sel)),
        hard_mean=summary(mean(hard, sel)),
        hard_bias=summary(mean(hard - matched, sel)),
    )
rec["retained_fraction"] = summary(mean(passed, allrows))
rec["matched_shift"] = summary(mean(matched, passed) - mean(matched, allrows))
rec["weighted_mean"] = summary(mean(weighted, allrows))
rec["weighted_mean_residual"] = summary(mean(weighted - matched, allrows))
for name, sel in [("all", allrows), ("four", nj == 4), ("five", nj == 5), ("six_plus", nj >= 6)]:
    rms_h = np.sqrt(mean((hard - matched) ** 2, sel))
    rms_w = np.sqrt(mean((weighted - matched) ** 2, sel))
    rec["errors"][name] = dict(
        events=int(sel.sum()),
        hard=summary(rms_h),
        weighted=summary(rms_w),
        relative_reduction_percent=summary(100 * (1 - rms_w / rms_h)),
    )
edges = np.arange(-1.5, 1.01, 0.25)
bins = np.digitize(matched, edges)
for b in range(len(edges) + 1):
    keep = bins == b
    rec["efficiency"].append(
        dict(
            lo=float(edges[b - 1]) if b else None,
            hi=float(edges[b]) if b < len(edges) else None,
            total=int(keep.sum()),
            passed=int(passed[keep].sum()),
            fraction=summary(mean(passed, keep)),
        )
    )
assert sum(x["passed"] for x in rec["efficiency"]) == passed.sum()
assert sum(x["total"] for x in rec["efficiency"]) == n
args.out.parent.mkdir(exist_ok=True, parents=True)
with args.out.open("x") as stream:
    print(json.dumps(rec, indent=2), file=stream)
print(json.dumps(rec["errors"]["all"], indent=2))
