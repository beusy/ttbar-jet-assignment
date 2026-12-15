"""Evaluate a trained run on one or more splits and produce metrics + plots.

    python -m toprec.hytop.evaluate --run-dir runs/<run> [--checkpoint best.pt] [--splits test val]

Outputs go to <run-dir>/eval_<split>/:
    metrics.json, predictions.npz, confusion_matrix.png, roc_curves.png, pr_curves.png,
    score_distributions.png, per_class_metrics.png, calibration.png, physics_masses.png
    (+ triplet_confidence.png for task.type=triplet)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .config import kinematic_indices, load_config, object_layout, task_class_names
from .data.dataset import GraphStore, build_loader
from .engine import compute_metrics, run_inference
from .losses import TargetBuilder, build_criterion
from .metrics import summary_line
from .models import build_model
from .physics import reconstruct
from .plotting import plot_classification_report, plot_masses, plot_triplet_confidence
from .utils import (
    Timer, amp_settings, configure_backends, get_device, load_checkpoint, load_json, save_json,
    setup_logger,
)


def evaluate_split(cfg: dict, model, device, run_dir: Path, split: str, logger, suffix: str = "") -> dict:
    store = GraphStore(Path(cfg["data"]["processed_dir"]) / split, in_memory=cfg["loader"].get("in_memory", True))
    loader = build_loader(cfg, store, train=False, device=device)
    task = cfg["task"]["type"]
    class_names = task_class_names(cfg)
    amp = amp_settings(device, cfg["training"].get("amp", "auto"))
    criterion = build_criterion(cfg, weight=None).to(device)  # unweighted loss for reporting

    with Timer() as tm:
        res = run_inference(model, loader, criterion, TargetBuilder(cfg), device, amp, desc=f"[{split}]")
    metrics = compute_metrics(res, class_names, task)
    metrics["inference_graphs_per_sec"] = len(store) / max(tm.elapsed, 1e-9)

    out_dir = run_dir / f"eval_{split}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics["ece"] = plot_classification_report(
        res["y"], res["probs"], metrics, class_names, out_dir,
        n_bins=int(cfg.get("evaluation", {}).get("calibration_bins", 15)))

    # triplet head: per-event arrays in split order (local b, q, q'[, b_lep] of the chosen candidate)
    trip = None
    if "triplet" in res:
        t, G = res["triplet"], len(store)
        trip = {"local": np.full((G, t["local"].shape[1]), -1, np.int16), "prob": np.full(G, np.nan, np.float32),
                "prob_true": np.full(G, np.nan, np.float32), "correct": np.zeros(G, bool),
                "valid": np.zeros(G, bool)}
        for k in ("correct_base", "in_topk"):
            if k in t:
                trip[k] = np.zeros(G, bool)
        for k in trip:
            trip[k][t["graph"]] = t[k]
        plot_triplet_confidence(trip, out_dir / "triplet_confidence.png",
                                with_b_lep=trip["local"].shape[1] == 4)

    phys_cfg = cfg.get("physics") or {}
    kin = kinematic_indices(cfg)
    if task in ("node", "triplet") and phys_cfg.get("enabled") and kin is not None:
        if len(res["probs"]) != store.num_nodes:
            logger.warning("prediction count != node count; skipping physics evaluation")
        else:
            n_cls = len(class_names)
            blep = phys_cfg.get("b_lep_class")
            jcol = object_layout(cfg)["jets"]
            jet_mask = None if jcol is None else np.asarray(store.arrays["x"][:, jcol]) > 0.5
            ph = reconstruct(res["probs"], res["y"], store.arrays["x"], store.ptr, kin,
                             int(phys_cfg["b_had_class"]), int(phys_cfg["w_jet_class"]),
                             int(blep) if blep is not None and int(blep) < n_cls else None,
                             triplet=trip["local"] if trip is not None else None, jet_mask=jet_mask)
            metrics["physics"] = ph["summary"]
            plot_masses(ph["arrays"], out_dir / "physics_masses.png", phys_cfg.get("mass_unit", "GeV"))

    save_json(metrics, out_dir / "metrics.json")
    if cfg.get("evaluation", {}).get("save_predictions", True):
        event_index = np.load(store.split_dir / "event_index.npy")
        extra = {f"triplet_{k}": v for k, v in trip.items()} if trip is not None else {}
        np.savez_compressed(
            out_dir / "predictions.npz",
            **extra,
            probs=res["probs"].astype(np.float16),
            y=res["y"].astype(np.int16),
            graph=res["event"],                       # index in the processed split
            source_event=event_index[res["event"]],   # row in the original HDF5 file(s)
            class_names=np.array(class_names),
        )

    logger.info(f"[{split}] {summary_line(metrics)} ece={metrics['ece']:.4f} "
                f"({metrics['inference_graphs_per_sec']:.0f} graphs/s)")
    for name, pc in metrics.get("per_class", {}).items():
        auc = metrics["roc_auc_per_class"].get(name, float("nan"))
        logger.info(f"    {name:>14s}  P={pc['precision']:.4f} R={pc['recall']:.4f} "
                    f"F1={pc['f1']:.4f} AUC={auc:.4f} n={pc['support']:,}")
    if "physics" in metrics:
        logger.info("    physics: " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                              for k, v in metrics["physics"].items()))
    logger.info(f"    plots -> {out_dir}")
    return metrics


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument("--splits", nargs="+", default=["test"], choices=["train", "val", "test"])
    p.add_argument("--config", default=None, help="defaults to <run-dir>/config.yaml")
    p.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    cfg = load_config(args.config or run_dir / "config.yaml", args.set)
    logger = setup_logger(run_dir)
    device = get_device(cfg["experiment"].get("device", "auto"))
    configure_backends(device)

    # stats.json (copied into the run at training time) fixes the input layout, e.g. which
    # validity flags exist; the normalisation values themselves come from the checkpoint.
    stats_path = run_dir / "stats.json"
    stats = load_json(stats_path) if stats_path.exists() else None
    model = build_model(cfg, stats).to(device)
    ckpt = load_checkpoint(run_dir / args.checkpoint)
    model.load_state_dict(ckpt["model"])
    logger.info(f"loaded {run_dir / args.checkpoint} (epoch {ckpt.get('epoch')}) on {device}")
    suffix = "" if args.checkpoint == "best.pt" else f"_{Path(args.checkpoint).stem}"
    for split in args.splits:
        evaluate_split(cfg, model, device, run_dir, split, logger, suffix)


if __name__ == "__main__":
    main()
