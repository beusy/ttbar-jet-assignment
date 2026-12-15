"""Predict the frozen equal-family mixture on one release shard with measured features only."""

import argparse
import copy
import hashlib
import json
import logging
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from .metrics import keys, require, sorted_keys
from .merged_graph.features import batch, read_block, topology
from .merged_graph.evaluate import load_features
from .merged_graph.model import from_state_dict
from .hytop.config import load_config
from .hytop.data.convert import convert_split
from .hytop.data.dataset import GraphStore, build_loader
from .hytop.models import build_model
from .hytop.utils import load_checkpoint, load_json

REPO = Path(__file__).resolve().parents[1]


def scatter_candidates(combos, cids, valid, probs, out_rows, block, lookup):
    # Unlike per-node predictions, graph_index selects the event for a full hypothesis.
    event, slot = np.nonzero(valid)
    cand = combos[cids[event, slot]]
    n = lookup.shape[0]
    require(((cand >= 0) & (cand < n)).all(), "Shortlist contains a padded jet")
    ci = lookup[tuple(cand.T)]
    require((ci >= 0).all(), "Shortlist contains a repeated jet")
    key = event.astype(np.int64) * block.shape[1] + ci
    require(len(np.unique(key)) == len(key), "Shortlist contains a duplicate W-symmetric assignment")
    block[out_rows[event], ci] = probs[event, slot]
    require(
        np.allclose(block[out_rows].sum(1, dtype="d"), 1, rtol=0, atol=2e-5), "Shortlist probability lost"
    )
    # Positive mass is required here so support coverage can be recovered from the stored probabilities.
    require(np.all(probs[event, slot] > 0), "Softmax underflow inside selected shortlist")


def w_membership(prob, table, n):
    """Marginalise complete assignments to the chance that each jet belongs to the W."""
    indicator = np.zeros((len(table), n), dtype=np.float64)
    indicator[np.arange(len(table))[:, None], table[:, 1:3]] = 1.0
    normalized = prob.astype(np.float64)
    normalized /= normalized.sum(axis=1, keepdims=True)
    return normalized @ indicator


def save_top(prob, table, rows, output):
    require(
        np.isfinite(prob).all()
        and (prob >= 0).all()
        and np.allclose(prob.sum(1, dtype="d"), 1, rtol=0, atol=2e-5),
        "Invalid posterior",
    )
    best = np.argsort(-prob, axis=1, kind="stable")[:, :2]
    output["pred"][rows] = table[best[:, 0]]
    output["runner_up"][rows] = table[best[:, 1]]
    output["log_probability"][rows] = np.log(np.take_along_axis(prob, best, axis=1))


def graph_batches(h5, counts):
    # Match original validation CPU batch shapes within each jet multiplicity across read blocks.
    tail = {}
    for start in range(0, len(counts), 4096):
        stop = min(start + 4096, len(counts))
        block = read_block(h5, slice(start, stop))
        for n in np.unique(counts[start:stop]):
            local = np.flatnonzero(counts[start:stop] == n)
            rows = start + local
            raw = {key: arr[local] for key, arr in block.items()}
            if n in tail:
                old_rows, old_raw = tail.pop(n)
                rows = np.concatenate((old_rows, rows))
                raw = {k: np.concatenate((old_raw[k], a)) for k, a in raw.items()}
            end = len(rows) // 128 * 128
            for i in range(0, end, 128):
                yield n, rows[i : i + 128], raw, np.arange(i, i + 128)
            if end != len(rows):
                tail[n] = rows[end:].copy(), {k: a[end:].copy() for k, a in raw.items()}
    for n, (rows, raw) in tail.items():
        yield n, rows, raw, np.arange(len(rows))


def model_paths():
    base = REPO / "checkpoints"
    return ([base / f"binned/{s}" for s in (42, 43, 44)], [base / f"hytop/{s}" for s in (42, 43)])


def verify_freeze():
    manifest = json.loads((REPO / "checkpoints/manifest.json").read_text())
    expected = manifest["files"]
    require(
        manifest["weights"]
        == {"binned/42": "1/6", "binned/43": "1/6", "binned/44": "1/6", "hytop/42": "1/4", "hytop/43": "1/4"},
        "Unexpected ensemble weights",
    )
    for name, digest in expected.items():
        if name.startswith("checkpoints/plain/"):
            continue
        actual = hashlib.sha256((REPO / name).read_bytes()).hexdigest()
        require(actual == digest, f"Frozen input differs: {name}")


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hdf5", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="Output directory for one evaluation split")
    ap.add_argument("--scratch", type=Path, default=None)
    ap.add_argument(
        "--w-marginals",
        action="store_true",
        help="Also save the W membership probability of each jet in mixed.npz.",
    )
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        ap.error("Choose an empty output directory for predictions.")
    torch.set_num_threads(2)
    verify_freeze()
    start = time.monotonic()
    gp, sp = model_paths()
    gm = [
        (
            from_state_dict(torch.load(p / "best.pt", map_location="cpu", weights_only=True)).eval(),
            np.load(p / "normalizer.npy"),
        )
        for p in gp
    ]
    configs = [load_config(p / "config.yaml", []) for p in sp]
    for name in ("data", "labels", "preprocessing", "loader"):
        require(configs[0][name] == configs[1][name], "Slim input definitions differ between seeds")
    sm = []
    for cfg, p in zip(configs, sp):
        model = build_model(cfg, load_json(p / "stats.json"))
        model.load_state_dict(load_checkpoint(p / "best.pt")["model"])
        sm.append(model.eval())
    cfg = copy.deepcopy(configs[0])
    cfg["labels"].update(node_mode="none", graph_key=None)
    cfg["data"].update(val_files=[str(a.hdf5.resolve())], max_events=None)
    cfg["loader"].update(num_workers=0, eval_batch_size=min(cfg["loader"].get("eval_batch_size", 128), 128))

    with tempfile.TemporaryDirectory(dir=a.scratch) as d:
        tmp = Path(d)
        native = load_features(tmp)
        with h5py.File(a.hdf5, "r") as f:
            key = keys(f["META/source_uuid"][:], f["META/source_entry"][:])
            _, ordered = sorted_keys(key)
            counts = f["INPUTS/Jets/MASK"][:].sum(1)
            require(len(key) == len(counts) > 0, "Key/feature count differs")
            tables = {n: topology(n) for n in np.unique(counts)}
            group = {n: np.flatnonzero(counts == n) for n in tables}
            subrow = np.empty(len(key), dtype=np.intp)
            mix, lookup = {}, {}
            for n, table in tables.items():
                subrow[group[n]] = np.arange(len(group[n]))
                mix[n] = np.memmap(tmp / f"mix{n}.bin", "f4", "w+", shape=(len(group[n]), len(table)))
                lookup[n] = np.full((n,) * 4, -1, dtype="i4")
                lookup[n][tuple(table.T)] = np.arange(len(table))
                lookup[n][tuple(table[:, [0, 2, 1, 3]].T)] = np.arange(len(table))
            outputs = {
                tag: {
                    "pred": np.empty((len(key), 4), dtype="i1"),
                    "runner_up": np.empty((len(key), 4), dtype="i1"),
                    "log_probability": np.empty((len(key), 2), dtype="f4"),
                }
                for tag in ("mixed", "bins42", "slim42")
            }
            if a.w_marginals:
                outputs["mixed"]["w_membership"] = np.zeros((len(key), 10), dtype=np.float64)
            for n, rows, raw, local in graph_batches(f, counts):
                idx = subrow[rows]
                for s, (model, norm) in enumerate(gm):
                    x = batch(raw, int(n), local, norm, native)
                    p = model(*(torch.from_numpy(v) for v in x)).float().log_softmax(1).exp().numpy()
                    if s == 0:
                        save_top(p, tables[n], rows, outputs["bins42"])
                        mix[n][idx] = p * (1.0 / 2 / 3)
                    else:
                        mix[n][idx] += p * (1.0 / 2 / 3)
        proc = tmp / "csr"
        convert_split(cfg, "val", proc, False, logging.getLogger("predict"))
        event_index = np.load(proc / "event_index.npy")
        np.testing.assert_array_equal(np.sort(event_index), np.arange(len(counts)))
        store = GraphStore(proc, in_memory=False)
        seen = np.zeros(len(counts), dtype=bool)
        for b in build_loader(cfg, store, train=False, device=torch.device("cpu")):
            rows = event_index[b.graph_index.numpy()]
            require(b.y_node is None and b.y_graph is None, "Unexpected inference labels")
            require(len(np.unique(rows)) == len(rows) and not seen[rows].any(), "Repeated rows")
            seen[rows] = True
            for s, model in enumerate(sm):
                out = model(b)
                combos = out["triplet_combos"].numpy()
                valid = out["rerank_valid"]
                p = out["rerank_logits"].float().masked_fill(~valid, -torch.inf).softmax(1).numpy()
                cids = out["rerank_cids"].numpy()
                for n in np.unique(counts[rows]):
                    pick = counts[rows] == n
                    which = rows[pick]
                    dense = np.zeros((len(which), len(tables[n])), dtype="f4")
                    scatter_candidates(
                        combos,
                        cids[pick],
                        valid.numpy()[pick],
                        p[pick],
                        np.arange(len(which)),
                        dense,
                        lookup[n],
                    )
                    if s == 0:
                        save_top(dense, tables[n], which, outputs["slim42"])
                    mix[n][subrow[which]] += dense * (1.0 / 2 / 2)
        require(seen.all(), "Incomplete predictions")
        for n, rows in group.items():
            for start_row in range(0, len(rows), 128):
                sl = slice(start_row, start_row + 128)
                save_top(mix[n][sl], tables[n], rows[sl], outputs["mixed"])
                if a.w_marginals:
                    outputs["mixed"]["w_membership"][rows[sl], :n] = w_membership(mix[n][sl], tables[n], n)
        tmp_bytes = sum(p.stat().st_size for p in tmp.rglob("*") if p.is_file())
    a.out.mkdir(parents=True, exist_ok=True)
    for tag, cols in outputs.items():
        dest = a.out / f"{tag}.npz"
        with tempfile.NamedTemporaryFile(dir=a.out, delete=False) as out_file:
            np.savez_compressed(out_file, source_uuid=key[:, :4].astype("u4"), source_entry=key[:, 4], **cols)
        Path(out_file.name).replace(dest)
    metadata = {
        "events": len(key),
        "device": "cpu",
        "threads": 2,
        "sorted_keys_sha256": hashlib.sha256(ordered.astype("<u8").tobytes()).hexdigest(),
        "temporary_file_bytes": tmp_bytes,
        "elapsed_seconds": time.monotonic() - start,
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
    }
    (a.out / "inference.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
