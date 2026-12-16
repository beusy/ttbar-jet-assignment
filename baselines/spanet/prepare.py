"""Build the pinned SPA-Net input layout from the HyTOP features, standardised with the training statistics."""

from pathlib import Path
import hashlib
import json
import os
import sys

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STATS = ROOT / "checkpoints/hytop/42/stats.json"
sys.path.insert(0, str(ROOT))
from toprec.hytop.data import FEATURES, LEPTON, MET, read_events

TARGET = ["TARGETS/had_top/b", "TARGETS/had_top/q1", "TARGETS/had_top/q2", "TARGETS/lep_top/b"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def convert(split, expected, inputs, *, raw_path, out_dir):
    path = out_dir / f"{split}.h5"
    x, _ = read_events(raw_path)
    stats = json.loads(STATS.read_text())
    names = stats["feature_names"]
    assert names == list(FEATURES)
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
        valid = np.asarray(mask[:], dtype=bool)
        y = np.column_stack([file[t][:] for t in TARGET])
        assert ((y >= 0) & (y < valid.sum(1)[:, None])).all() and (np.diff(np.sort(y, axis=1), axis=1) > 0).all()
        slots = {"Jets": slice(0, m), "Lepton": LEPTON, "Met": MET}
        for group, cols in feat.items():
            for col in cols:
                i = names.index(col.removesuffix("_valid"))
                v = x[:, slots[group], i]
                if col.endswith("_valid"):
                    v = (~np.isnan(v)).astype("f4")
                else:
                    v = np.clip(np.nan_to_num((v - av[i]) / sd[i], nan=0), -10, 10)
                file[f"INPUTS/{group}/{col}"][:] = v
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
