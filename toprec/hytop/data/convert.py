"""Convert raw HDF5 files (train / val / test) into a compact graph dataset.

    python -m toprec.hytop.data.convert --config checkpoints/hytop/42/config.yaml [--splits train val test] [--overwrite]

Output per split (`<processed_dir>/<split>/`), CSR layout, PyG-style:
    x.npy        float32 [total_nodes, F]   raw node features of all events, concatenated
                                            (NaN = invalid measurement / feature absent)
    ptr.npy      int64   [n_graphs + 1]     event g owns nodes ptr[g]:ptr[g+1]
    y_node.npy   int8    [total_nodes]      node labels      (if available)
    y_graph.npy  int64   [n_graphs]         event labels     (if available)
    event_index.npy int64 [n_graphs]        row of the event in the original HDF5 file(s)
    meta.json

Edges are NOT stored: they are built on the fly on the training device
(fully-connected or kNN), which needs O(n) instead of O(n^2) disk/RAM per event.

`<processed_dir>/stats.json` holds normalisation statistics and class counts,
computed on the TRAIN split only and reused for val/test.

Memory: pass 1 only counts nodes per event, pass 2 streams chunks of
`data.chunk_size` events straight into pre-allocated memory-mapped .npy files,
so peak RAM is ~one chunk regardless of the dataset size.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap
from tqdm import tqdm

from ..config import (
    add_config_args, input_feature_names, load_config, num_node_classes, resolve_files,
)
from ..utils import load_json, save_json, setup_logger
from .hdf5_reader import HDF5EventReader

SPLITS = ("train", "val", "test")


def config_signature(cfg: dict, include_max_events: bool = True) -> str:
    """Hash of everything that changes the processed arrays.

    include_max_events=False gives the *layout* signature (feature columns, labels,
    files): what training must agree with, whatever subset size was converted.
    """
    skip = {"chunk_size", "processed_dir"} | (set() if include_max_events else {"max_events"})
    relevant = {"data": {k: v for k, v in cfg["data"].items() if k not in skip},
                "labels": cfg["labels"]}
    return hashlib.sha1(json.dumps(relevant, sort_keys=True, default=str).encode()).hexdigest()[:12]


class RunningStats:
    """Per-column mean/variance over VALID (finite) values only.

    Numerically stable Chan et al. parallel update, with a separate count per
    column so that missing tagger scores do not bias the statistics.
    """

    def __init__(self, n_cols: int):
        self.n = np.zeros(n_cols, np.float64)
        self.mean = np.zeros(n_cols, np.float64)
        self.m2 = np.zeros(n_cols, np.float64)
        self.min = np.full(n_cols, np.inf)
        self.max = np.full(n_cols, -np.inf)

    def update(self, x: np.ndarray) -> None:
        if len(x) == 0:
            return
        x = x.astype(np.float64, copy=False)
        valid = np.isfinite(x)
        nb = valid.sum(0).astype(np.float64)
        zeros = np.zeros_like(nb)
        mb = np.divide(np.where(valid, x, 0.0).sum(0), nb, out=zeros.copy(), where=nb > 0)
        m2b = (np.where(valid, x - mb, 0.0) ** 2).sum(0)
        tot = self.n + nb
        delta = mb - self.mean
        self.mean += delta * np.divide(nb, tot, out=zeros.copy(), where=tot > 0)
        self.m2 += m2b + delta**2 * np.divide(self.n * nb, tot, out=zeros.copy(), where=tot > 0)
        self.n = tot
        self.min = np.minimum(self.min, np.where(valid, x, np.inf).min(0))
        self.max = np.maximum(self.max, np.where(valid, x, -np.inf).max(0))

    @property
    def std(self) -> np.ndarray:
        std = np.sqrt(self.m2 / np.maximum(self.n - 1, 1))
        return np.where(self.n > 1, std, 1.0)  # columns without valid values -> identity


def _split_files(cfg: dict, split: str) -> list[str]:
    return resolve_files(cfg["data"][f"{split}_files"])


def convert_split(cfg: dict, split: str, out_dir: Path, compute_stats: bool, logger) -> dict | None:
    files = _split_files(cfg, split)
    chunk = int(cfg["data"]["chunk_size"])
    min_nodes = int(cfg["data"].get("min_nodes", 1))
    max_events = cfg["data"].get("max_events")
    feat_names = input_feature_names(cfg)
    n_feat = len(feat_names)
    has_node = cfg["labels"].get("node_mode", "none") != "none"
    has_graph = bool(cfg["labels"].get("graph_key"))
    n_node_cls = num_node_classes(cfg)

    # ---------------------------------------------------------------- pass 1: count
    counts, file_events = [], []
    for f in files:
        with HDF5EventReader(f, cfg) as r:
            file_events.append(r.num_events)
            for c in tqdm(r.iter_counts(chunk), total=math.ceil(r.num_events / chunk),
                          desc=f"[{split}] counting {Path(f).name}", leave=False):
                counts.append(c)
    counts = np.concatenate(counts)
    keep = counts >= min_nodes
    if max_events:
        sel = np.flatnonzero(keep)[: int(max_events)]
        keep = np.zeros_like(keep)
        keep[sel] = True
    kept_counts = counts[keep]
    n_graphs, n_nodes = int(keep.sum()), int(kept_counts.sum())
    logger.info(f"[{split}] {len(counts):,} events in {len(files)} file(s) -> keeping "
                f"{n_graphs:,} graphs / {n_nodes:,} nodes "
                f"(dropped {int((counts < min_nodes).sum()):,} with < {min_nodes} nodes)")
    if n_graphs == 0:
        raise RuntimeError(f"[{split}] no events left after filtering")

    # ---------------------------------------------------------------- allocate
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    x_mm = open_memmap(out_dir / "x.npy", mode="w+", dtype=np.float32, shape=(n_nodes, n_feat))
    yn_mm = (open_memmap(out_dir / "y_node.npy", mode="w+", dtype=np.int8, shape=(n_nodes,))
             if has_node else None)
    y_graph = np.empty(n_graphs, np.int64) if has_graph else None
    ptr = np.zeros(n_graphs + 1, np.int64)
    np.cumsum(kept_counts, out=ptr[1:])

    log_cols = [feat_names.index(f) for f in cfg["preprocessing"].get("log_features") or []]
    rstats = RunningStats(n_feat) if compute_stats else None
    node_cls = np.zeros(n_node_cls, np.int64)
    graph_cls: dict[int, int] = {}
    invalid = np.zeros(n_feat, np.int64)  # per feature: NaN (invalid / missing) entries
    n_inf = 0

    # ---------------------------------------------------------------- pass 2: fill
    ev = node_pos = g_pos = 0
    for f in files:
        with HDF5EventReader(f, cfg) as r:
            for ch in tqdm(r.iter_chunks(chunk), total=math.ceil(r.num_events / chunk),
                           desc=f"[{split}] converting {Path(f).name}"):
                n = len(ch["x"])
                k = keep[ev: ev + n]
                ev += n
                if not k.any():
                    continue
                m = ch["mask"][k]
                flat = ch["x"][k][m]  # [nodes_in_chunk, F]  only real objects: padding dropped here
                inf = np.isinf(flat)
                if inf.any():  # treat +-inf like any other invalid measurement
                    n_inf += int(inf.sum())
                    flat[inf] = np.nan
                invalid += np.isnan(flat).sum(0)
                nn, ng = len(flat), int(k.sum())
                if not np.array_equal(m.sum(1), kept_counts[g_pos: g_pos + ng]):
                    raise RuntimeError("node counts differ between pass 1 and 2 (non-deterministic mask?)")

                x_mm[node_pos: node_pos + nn] = flat
                if has_node:
                    yn = ch["y_node"][k][m]
                    if yn.max(initial=0) >= n_node_cls:
                        raise ValueError(f"node label {yn.max()} >= number of node classes {n_node_cls}")
                    yn_mm[node_pos: node_pos + nn] = yn.astype(np.int8)
                    node_cls += np.bincount(yn[yn >= 0], minlength=n_node_cls)[:n_node_cls]
                if has_graph:
                    yg = ch["y_graph"][k]
                    y_graph[g_pos: g_pos + ng] = yg
                    for c, cnt in zip(*np.unique(yg, return_counts=True)):
                        graph_cls[int(c)] = graph_cls.get(int(c), 0) + int(cnt)
                if rstats is not None:
                    t = flat.astype(np.float64)
                    if log_cols:
                        t[:, log_cols] = np.log1p(np.clip(t[:, log_cols], 0, None))
                    rstats.update(t)
                node_pos += nn
                g_pos += ng

    assert node_pos == n_nodes and g_pos == n_graphs, "conversion bookkeeping mismatch"
    x_mm.flush()
    del x_mm
    if yn_mm is not None:
        yn_mm.flush()
        del yn_mm
    np.save(out_dir / "ptr.npy", ptr)
    np.save(out_dir / "event_index.npy", np.flatnonzero(keep).astype(np.int64))
    if y_graph is not None:
        np.save(out_dir / "y_graph.npy", y_graph)
    if n_inf:
        logger.warning(f"[{split}] {n_inf:,} infinite feature values marked invalid")
    if invalid.any():
        logger.info(f"[{split}] invalid fraction per feature: " + ", ".join(
            f"{n}={c / n_nodes:.2%}" for n, c in zip(feat_names, invalid) if c))

    meta = {
        "split": split,
        "files": files,
        "file_events": file_events,
        "n_graphs": n_graphs,
        "n_nodes": n_nodes,
        "feature_names": feat_names,
        "has_node_labels": has_node,
        "has_graph_labels": has_graph,
        "max_nodes": int(kept_counts.max()),
        "mean_nodes": float(kept_counts.mean()),
        "nodes_per_graph_hist": np.bincount(kept_counts).tolist(),
        "node_class_counts": node_cls.tolist(),
        "graph_class_counts": graph_cls,
        "invalid_counts": invalid.tolist(),
        "infinite_values": n_inf,
        "signature": config_signature(cfg),
    }
    save_json(meta, out_dir / "meta.json")
    logger.info(f"[{split}] node classes {dict(zip(cfg['labels']['node_class_names'], node_cls.tolist()))}"
                if has_node else f"[{split}] done")

    if rstats is None:
        return None
    no_std = set(cfg["preprocessing"].get("no_standardize") or [])
    no_std |= {n for n in feat_names if n.startswith("is_")}  # object-type one-hots
    standardize = [n not in no_std for n in feat_names]
    mean = np.where(standardize, rstats.mean, 0.0)
    std = np.where(standardize, np.maximum(rstats.std, 1e-6), 1.0)
    return {
        "feature_names": feat_names,
        "log_features": [feat_names[i] for i in log_cols],
        "standardize": standardize,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "transformed_min": rstats.min.tolist(),
        "transformed_max": rstats.max.tolist(),
        "valid_counts": rstats.n.astype(np.int64).tolist(),
        "invalid_counts": invalid.tolist(),
        "node_class_counts": node_cls.tolist(),
        "graph_class_counts": graph_cls,
        "n_graphs": n_graphs,
        "n_nodes": n_nodes,
        "signature": config_signature(cfg),
        "layout_signature": config_signature(cfg, include_max_events=False),
    }


def is_up_to_date(cfg: dict, split_dir: Path) -> bool:
    meta_p = split_dir / "meta.json"
    return meta_p.exists() and load_json(meta_p).get("signature") == config_signature(cfg)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    p.add_argument("--overwrite", action="store_true", help="re-convert even if up to date")
    args = p.parse_args()

    cfg = load_config(args.config, args.set)
    out_root = Path(cfg["data"]["processed_dir"])
    out_root.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_root)
    stats_path = out_root / "stats.json"

    for split in args.splits:
        split_dir = out_root / split
        if not args.overwrite and is_up_to_date(cfg, split_dir) and (split != "train" or stats_path.exists()):
            logger.info(f"[{split}] up to date, skipping (use --overwrite to force)")
            continue
        stats = convert_split(cfg, split, split_dir, compute_stats=(split == "train"), logger=logger)
        if stats is not None:
            save_json(stats, stats_path)
            logger.info(f"wrote normalisation stats -> {stats_path}")

    if not stats_path.exists():
        logger.warning("stats.json missing: convert the train split before training")


if __name__ == "__main__":
    main()
