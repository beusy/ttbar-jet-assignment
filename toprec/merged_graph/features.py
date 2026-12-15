"""Measured inputs for the released merged-graph checkpoint."""
from functools import lru_cache

import numpy as np


TAG_NAMES = (
    "UParTB", "UParTCvB", "UParTCvL", "UParTCvNotB", "UParTQvG",
    "PNetB", "PNetCvB", "PNetCvL", "PNetCvNotB", "PNetQvG",
    "RobustParTB", "ParTPosvsNeg", "ParTPositive", "ParTNegative", "ParTZero", "Qk05", "Qk10",
)


@lru_cache(None)
def topology(n):
    """Historical legal assignment order (bh, sorted W pair, bl)."""
    n = int(n)
    if not 4 <= n <= 10:
        raise ValueError(f"Unsupported number of jets {n}")
    h = np.array([(b, i, j) for b in range(n) for i in range(n) for j in range(i+1, n)
                  if b != i and b != j], dtype=np.int64)
    return np.array([(*triple, bl) for triple in h for bl in range(n) if bl not in triple],
                    dtype=np.int64)


def read_block(h5, rows):
    def columns(group, names, dtype):
        values = np.stack([h5[f"{group}/{name}"][rows] for name in names], axis=-1)
        return np.ascontiguousarray(values, dtype=dtype)

    mask = h5["INPUTS/Jets/MASK"][rows].astype(bool)
    nj = mask.sum(axis=1)
    if not np.array_equal(mask, np.arange(10) < nj[:, None]) or not ((4 <= nj) & (nj <= 10)).all():
        raise ValueError("Expected 4 to 10 unpadded jets followed by padding")
    jets = columns("PHYSICS/Jets", ("pt", "eta", "phi", "mass"), np.float64)
    jets[~mask] = 0
    return {
        "mask": mask, "physical_jets": jets,
        "lepton": columns("PHYSICS/Lepton", ("pt", "eta", "phi", "mass", "charge"), np.float64),
        "met": columns("PHYSICS/Met", ("pt", "phi"), np.float64),
        "tags": columns("INPUTS/Jets", TAG_NAMES, np.float32),
        "tag_valid": columns("VALIDITY/Jets", TAG_NAMES, bool),
    }


def batch(raw, n, rows, norm, native):
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    total = len(rows)
    nh = n*(n-1)*(n-2)//2
    out = [np.empty(shape, dtype="f4") for shape in (
        (total,n,39), (total,7), (total,n,n,6), (total,nh,22), (total,n,6))]
    args = [rows, raw["physical_jets"], raw["lepton"], raw["met"],
            raw["tags"], raw["tag_valid"], norm, *out]
    if native(total, n, *[a.ctypes.data for a in args]):
        raise ValueError("Native feature transformation failed")
    tag = raw["tags"][rows, :n, :15].copy()
    valid = raw["tag_valid"][rows, :n, :15].copy()
    neg = raw["lepton"][rows, 4] < 0
    tag[neg, :, 11] = 1 - tag[neg, :, 11]
    tag[neg, :, 12:14] = tag[neg, :, 12:14][:, :, ::-1].copy()
    valid[neg, :, 12:14] = valid[neg, :, 12:14][:, :, ::-1].copy()
    x = np.clip(tag, 1e-5, 1-1e-5)
    features = np.where(valid, (np.log(x) - np.log1p(-x))/3, 0)
    out[0] = np.concatenate((out[0], features), axis=2)
    return out
