"""Build the pinned SPA-Net input layout from the keyed, training-standardised group CSR."""

from pathlib import Path
import hashlib
import os

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CSR = ROOT / "checkpoints/hytop/42"
TARGET = ["TARGETS/had_top/b", "TARGETS/had_top/q1", "TARGETS/had_top/q2", "TARGETS/lep_top/b"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def convert(split, expected, inputs, stats, clip, *, raw_path, cache_path, out_dir):
    path = out_dir / f"{split}.h5"
    cache = cache_path
    ptr, x, rows = [np.load(cache / f"{name}.npy", mmap_mode="r") for name in ("ptr", "x", "event_index")]
    if not np.array_equal(rows, np.arange(expected)) or len(ptr) != expected + 1:
        raise ValueError("CSR row order differs from raw HDF5")
    names = stats["feature_names"]
    assert not stats["log_features"]
    av = np.asarray(stats["mean"], dtype="f4")
    sd = np.asarray(stats["std"], dtype="f4")
    feat = {"Jets": inputs["SEQUENTIAL"]["Jets"], **inputs["GLOBAL"]}
    with h5py.File(raw_path) as raw, h5py.File(path.with_suffix(".tmp.h5"), "w") as file:
        mask = raw["INPUTS/Jets/MASK"]
        n, m = mask.shape
        assert n == expected and m == 10
        for group, columns in feat.items():
            for col in columns:
                file.create_dataset(f"INPUTS/{group}/{col}", (n, m) if group == "Jets" else (n,), dtype="f4")
        file["INPUTS/Jets/MASK"] = mask[:]
        for target in TARGET:
            file[target] = raw[target][:].astype("i8")
        for particle in ["had_top", "lep_top"]:
            file[f"TARGETS/{particle}/MASK"] = np.ones(n, dtype="?")
            file[f"TARGETS/{particle}/WEIGHT"] = np.ones(n, dtype="f4")
        for lo in range(0, n, 4096):
            hi = min(lo + 4096, n)
            valid = np.asarray(mask[lo:hi], dtype=bool)
            nj = valid.sum(1)
            assert np.array_equal(valid, np.arange(m)[None] < nj[:, None])
            assert np.array_equal(np.diff(ptr[lo : hi + 1]), nj + 2)
            y = np.column_stack([file[t][lo:hi] for t in TARGET])
            assert ((y >= 0) & (y < nj[:, None])).all() and (np.diff(np.sort(y, axis=1), axis=1) > 0).all()
            block = np.asarray(x[ptr[lo] : ptr[hi]], dtype="f4")
            base = ptr[lo:hi] - ptr[lo]
            row, slot = np.nonzero(valid)
            positions = {"Jets": base[row] + slot, "Lepton": base + nj, "Met": base + nj + 1}
            for group, cols in feat.items():
                ix = positions[group]
                assert (block[ix, names.index("is_" + group.lower())] == 1).all()
                for col in cols:
                    i = names.index(col.removesuffix("_valid"))
                    v = block[ix, i]
                    if col.endswith("_valid"):
                        v = (~np.isnan(v)).astype("f4")
                    else:
                        v = np.clip(
                            np.nan_to_num((v - av[i]) / sd[i], nan=0, posinf=0, neginf=0), -clip, clip
                        )
                    if group == "Jets":
                        dense = np.zeros(valid.shape, dtype="f4")
                        dense[row, slot] = v
                        v = dense
                    file[f"INPUTS/{group}/{col}"][lo:hi] = v
        with h5py.File(out_dir / f"{split}_keys.tmp.h5", "w") as out:
            for name in ["source_uuid", "source_entry"]:
                out[name] = raw[f"META/{name}"][:]
            uuid, entry = out["source_uuid"][:], out["source_entry"][:]
            assert uuid.shape == (n, 4) and uuid.dtype.itemsize == 4
            packed_uuid = np.ascontiguousarray(uuid).view("V16").reshape(n)
            assert len(np.unique(np.rec.fromarrays([packed_uuid, entry], names=["uuid", "entry"]))) == n
    input_hash = digest(path.with_suffix(".tmp.h5"))
    with h5py.File(out_dir / f"{split}_keys.tmp.h5", "r+") as out:
        out.attrs["converted_sha256"] = input_hash
    os.replace(out_dir / f"{split}_keys.tmp.h5", out_dir / f"{split}_keys.h5")
    os.replace(path.with_suffix(".tmp.h5"), path)
    return {
        "file": path.name,
        "rows": n,
        "bytes": path.stat().st_size,
        "input_sha256": input_hash,
        "source_entries_sha256": hashlib.sha256(entry.tobytes()).hexdigest(),
    }
