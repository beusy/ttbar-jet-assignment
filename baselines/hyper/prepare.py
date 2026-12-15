"""Precompute exactly the upstream, fixed-order PyG batches on the two open inputs."""

import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch_geometric.loader import DataLoader
from HyPER.data import HyPERDataset
from convert import EXTRA23, convert_split, write_config

ROOT = Path(__file__).resolve().parents[2] / "work/hyper"
BATCH = 512
CHUNK = BATCH * 16
SIZES = {"train": 800_000, "val": 60_000}
FILES = {"train": "train-000.h5", "val": "validation-000.h5"}


def source_path(split):
    return ROOT.parent / "selection" / FILES[split]


def slice_input(source, path, start, stop, include_truth=True):
    fields = [
        "INPUTS/Jets/MASK",
        *["INPUTS/Jets/" + k for name in EXTRA23 for k in (name, name + "_valid")],
        *["PHYSICS/Jets/" + k for k in ("pt", "eta", "phi", "mass")],
        *["PHYSICS/Lepton/" + k for k in ("pt", "eta", "phi", "mass", "charge")],
        "PHYSICS/Met/pt",
        "PHYSICS/Met/phi",
        *["TARGETS/" + k for k in ("lep_top/b", "had_top/b", "had_top/q1", "had_top/q2")],
    ]
    with h5py.File(path, "w") as h:
        for field in fields:
            if include_truth or not field.startswith("TARGETS/"):
                h[field] = source[field][start:stop]
        if not include_truth:
            # Upstream requires labels to build a graph. Model.forward() never uses them.
            mask = h["INPUTS/Jets/MASK"][:]
            assert np.all(mask.sum(1) >= 4)
            dummy = np.argsort(~mask, axis=1, kind="stable")[:, :4]
            for i, role in enumerate(("had_top/b", "had_top/q1", "had_top/q2", "lep_top/b")):
                h["TARGETS/" + role] = dummy[:, i]
        for key in ("source_uuid", "source_entry"):
            h["META/" + key] = source["META/" + key][start:stop]


def check_batch_identity(batch, masks, eta, phi):
    """Verify graph order via two untransformed measured fields for every retained jet."""
    nj = masks.sum(1)
    np.testing.assert_array_equal(batch.ptr.diff().numpy(), nj + 2)
    jets = batch.x[batch.x[:, -1] == 1]
    np.testing.assert_array_equal(jets[:, 1].numpy(), eta[masks].astype(np.float32))
    np.testing.assert_array_equal(jets[:, 2].numpy(), phi[masks].astype(np.float32))


def prepare(split, first=False):
    expected = SIZES[split]
    cache = ROOT / "cache" / split
    cache.mkdir(parents=True, exist_ok=True)
    with h5py.File(source_path(split)) as source:
        assert len(source["INPUTS/Jets/MASK"]) == expected
        for start in range(0, expected, CHUNK):
            stop = min(start + CHUNK, expected)
            marker = cache / f"chunk-{start:06}.json"
            if marker.exists():
                if first:
                    return
                continue
            t0 = time.monotonic()
            with tempfile.TemporaryDirectory(dir=os.getenv("SLURM_TMPDIR")) as directory:
                tmp = Path(directory)
                raw = tmp / "raw" / "part.h5"
                slice_input(source, tmp / "input.h5", start, stop)
                n, names, globals_ = convert_split(tmp / "input.h5", raw, EXTRA23)
                write_config(tmp, names, globals_)
                if start == 0:
                    shutil.copyfile(tmp / "config.yaml", cache / "config.yaml")
                dataset = HyPERDataset(str(tmp), "part")
                assert len(dataset) == n == stop - start
                masks = source["INPUTS/Jets/MASK"][start:stop]
                nj = masks.sum(1)
                np.testing.assert_array_equal(dataset.slices["x"].diff().numpy(), nj + 2)
                batches = DataLoader(
                    dataset, batch_size=BATCH, shuffle=False, follow_batch=["edge_attr", "hyperedge_index"]
                )
                for j, batch in enumerate(batches):
                    if not all(torch.isfinite(getattr(batch, k)).all() for k in ("x", "edge_attr", "u")):
                        raise ValueError(f"Nonfinite input: {split}, start={start}, batch={j}")
                    assert int(batch.hyperedge_attr_t.sum()) == 2 * batch.num_graphs
                    batch_count = batch.num_graphs
                    outfile = cache / f"batch-{start // BATCH + j:04}.pt"
                    torch.save(batch.to_dict(), outfile.with_suffix(".tmp"))
                    os.replace(outfile.with_suffix(".tmp"), outfile)
                assert batch_count == (n - 1) % BATCH + 1
            record = {"start": start, "stop": stop, "seconds": time.monotonic() - t0}
            marker.write_text(json.dumps(record))
            print(split, record, flush=True)
            if first:
                return


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", action="store_true")
    opts = parser.parse_args()
    for part in ("val", "train"):
        prepare(part, first=True)
    if not opts.first:
        for part in ("val", "train"):
            prepare(part)
