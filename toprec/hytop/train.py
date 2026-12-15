"""Train a GNN for top-quark reconstruction.

    python -m toprec.hytop.train --config checkpoints/hytop/42/config.yaml [--set model.conv=gatv2 ...]
    python -m toprec.hytop.train --resume runs/<run>          # continue from last.pt
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import torch

from . import continuation
from .config import add_config_args, input_feature_names, load_config, save_config, task_class_names
from .data.convert import config_signature
from .data.dataset import GraphStore, build_loader
from .engine import MONITOR_KEYS, compute_metrics, history_row, is_better, run_inference, train_one_epoch
from .evaluate import evaluate_split
from .losses import TargetBuilder, build_criterion, class_weights, estimate_edge_counts, target_counts
from .metrics import summary_line
from .models import build_model
from .plotting import plot_training_curves
from .utils import (
    amp_settings, configure_backends, count_parameters, get_device, load_checkpoint, load_json,
    make_grad_scaler, memory_report, save_checkpoint, save_json, set_seed, setup_logger,
)


# ----------------------------------------------------------------------------- optimisation
def build_optimizer(model: torch.nn.Module, cfg: dict, device: torch.device) -> torch.optim.Optimizer:
    t = cfg["training"]
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # no weight decay on biases and norm parameters
        (no_decay if p.ndim <= 1 or name.endswith(".bias") else decay).append(p)
    groups = [{"params": decay, "weight_decay": float(t["weight_decay"])},
              {"params": no_decay, "weight_decay": 0.0}]
    lr = float(t["lr"])
    kind = t.get("optimizer", "adamw")
    if kind in ("adamw", "adam"):
        cls = torch.optim.AdamW if kind == "adamw" else torch.optim.Adam
        kw = dict(lr=lr, betas=tuple(t.get("betas", (0.9, 0.999))))
        if device.type == "cuda":
            try:
                return cls(groups, fused=True, **kw)  # single fused kernel per step
            except (TypeError, RuntimeError):
                pass
        return cls(groups, **kw)
    if kind == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=0.9, nesterov=True)
    raise ValueError(f"unknown optimizer '{kind}'")


def build_scheduler(opt, cfg: dict, steps_per_epoch: int, monitor_mode: str):
    """Returns (scheduler, step_per_batch)."""
    t = cfg["training"]
    kind = t.get("scheduler", "cosine")
    epochs = int(t["epochs"])
    total = max(1, epochs * steps_per_epoch)
    warm = int(float(t.get("warmup_epochs", 0)) * steps_per_epoch)
    if kind == "cosine":
        min_ratio = float(t.get("min_lr", 0.0)) / float(t["lr"])

        def lr_lambda(step: int) -> float:
            if warm and step < warm:
                return (step + 1) / warm
            prog = min(1.0, (step - warm) / max(1, total - warm))
            return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))

        return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda), True
    if kind == "onecycle":
        pct = min(0.5, max(0.01, float(t.get("warmup_epochs", 1)) / max(epochs, 1)))
        return torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(t["lr"]), total_steps=total + 1,
                                                   pct_start=pct), True
    if kind == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode=monitor_mode, factor=float(t.get("plateau_factor", 0.5)),
            patience=int(t.get("plateau_patience", 3)), min_lr=float(t.get("min_lr", 0.0))), False
    if kind == "none":
        return None, False
    raise ValueError(f"unknown scheduler '{kind}'")


def write_history(history: list[dict], run_dir: Path) -> None:
    save_json(history, run_dir / "history.json")
    keys = list(dict.fromkeys(k for row in history for k in row))
    with open(run_dir / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(history)


# ----------------------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p, required=False)
    p.add_argument("--resume", default=None, metavar="RUN_DIR", help="resume a run from its last.pt")
    p.add_argument("--directory", type=Path, help="explicit new-run destination")
    p.add_argument("--stop-after-epoch", type=int, help="replay fixture only")
    args = p.parse_args()
    continuation.install()
    if not args.config and not args.resume:
        p.error("either --config or --resume is required")

    # ---------------------------------------------------------------- run directory + config
    if args.resume:
        run_dir = Path(args.resume)
        cfg = load_config(run_dir / "config.yaml", args.set)
    else:
        cfg = load_config(args.config, args.set)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_dir = args.directory or Path(cfg["experiment"]["output_dir"]) / f"{cfg['experiment']['name']}_{stamp}"
        if (run_dir / "last.pt").exists():
            raise ValueError("Use --resume with an existing committed epoch")
        run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    logger = setup_logger(run_dir)
    logger.info(f"run directory: {run_dir}")

    set_seed(int(cfg["experiment"]["seed"]), bool(cfg["experiment"].get("deterministic", False)))
    device = get_device(cfg["experiment"].get("device", "auto"))
    if cfg["experiment"]["device"] == "cuda" and device.type != "cuda":
        raise RuntimeError("Expected an allocated CUDA GPU")
    configure_backends(device)
    logger.info(f"device: {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))

    # ---------------------------------------------------------------- data
    processed = Path(cfg["data"]["processed_dir"])
    stats_path = processed / "stats.json"
    if not stats_path.exists():
        raise FileNotFoundError(f"{stats_path} missing: run `python -m toprec.hytop.data.convert --config ...` first")
    stats = load_json(stats_path)
    if stats["feature_names"] != input_feature_names(cfg):
        raise ValueError("processed features differ from the config; re-run the conversion")
    if stats.get("layout_signature") != config_signature(cfg, include_max_events=False):
        logger.warning("data/labels config changed since conversion; consider re-running convert --overwrite")
    save_json(stats, run_dir / "stats.json")

    in_mem = bool(cfg["loader"].get("in_memory", True))
    train_store = GraphStore(processed / "train", in_memory=in_mem)
    val_store = GraphStore(processed / "val", in_memory=in_mem)
    train_loader = build_loader(cfg, train_store, train=True, device=device)
    val_loader = build_loader(cfg, val_store, train=False, device=device)
    logger.info(f"train: {len(train_store):,} graphs / {train_store.num_nodes:,} nodes | "
                f"val: {len(val_store):,} graphs | {len(train_loader)} steps/epoch")

    # ---------------------------------------------------------------- model
    task = cfg["task"]["type"]
    class_names = task_class_names(cfg)
    model = build_model(cfg, stats).to(device)
    logger.info(f"model: {cfg['model']['conv']} x{cfg['model']['num_layers']}, "
                f"hidden {cfg['model']['hidden_dim']}, {count_parameters(model):,} parameters, "
                f"task={task}, classes={class_names}")
    logger.info(f"node inputs: {stats['feature_names']} + validity flags {model.flag_features}")
    targets = TargetBuilder(cfg)

    if not args.resume and (model.edge_normalizer is not None or model.triplet_normalizer is not None):
        model.fit_edge_normalizer(train_loader, device, int(cfg["graph"].get("edge_stats_batches", 50)))
        logger.info("fitted edge/triplet feature normalisers on training batches")
    if task == "triplet":
        logger.info(f"triplet head: {cfg['task'].get('triplet')}")

    counts = target_counts(cfg, stats)
    if counts is None:
        counts = estimate_edge_counts(model, train_loader, targets, device)
    weight = class_weights(cfg["training"].get("class_weights"), counts, len(class_names))
    if weight is not None:
        logger.info("class weights: " + ", ".join(f"{n}={w:.3f}" for n, w in zip(class_names, weight.tolist())))
    criterion = build_criterion(cfg, weight).to(device)

    # ---------------------------------------------------------------- optimisation
    monitor = cfg["training"].get("monitor", "val_loss")
    monitor_key, monitor_mode = MONITOR_KEYS[monitor]
    accum = max(1, int(cfg["training"].get("accumulate_steps", 1)))
    steps_per_epoch = math.ceil(len(train_loader) / accum)
    optimizer = build_optimizer(model, cfg, device)
    scheduler, per_batch = build_scheduler(optimizer, cfg, steps_per_epoch, monitor_mode)
    amp = amp_settings(device, cfg["training"].get("amp", "auto"))
    scaler = make_grad_scaler(amp[2])
    logger.info(f"AMP: {amp[1] if amp[0] else 'off'}")

    start_epoch, best, bad_epochs, history = 1, None, 0, []
    if args.resume:
        ckpt = load_checkpoint(run_dir / "last.pt")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scheduler is not None and ckpt.get("scheduler"):
            scheduler.load_state_dict(ckpt["scheduler"])
        if scaler is not None and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best, bad_epochs, history = ckpt["best"], ckpt["bad_epochs"], ckpt["history"]
        logger.info(f"resumed from epoch {ckpt['epoch']} (best {monitor}={best})")

    # training.ema_decay > 0: exponential moving average of the weights; validation, best.pt and the
    # final evaluation use the averaged weights (last.pt keeps the raw ones for --resume)
    ema = None
    ema_decay = float(cfg["training"].get("ema_decay", 0) or 0)
    if ema_decay > 0:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay), use_buffers=True)
        if args.resume and ckpt.get("ema"):
            ema.load_state_dict(ckpt["ema"])
        logger.info(f"EMA of weights (decay {ema_decay}) for validation, best.pt and evaluation")

    best_model = None
    if args.resume:
        best_model = ckpt["best_model"]
        if best_model is not None:
            save_checkpoint(best_model, run_dir / "best.pt")
        continuation.restore(ckpt["rng"])
        del ckpt

    if cfg["training"].get("compile", False):
        model.compile_backbone()
        logger.info("backbone compiled with torch.compile")

    def checkpoint(epoch: int, full: bool) -> dict:
        eval_model = ema.module if ema is not None else model
        state = {"epoch": epoch, "model": (model if full else eval_model).state_dict(), "best": best,
                 "monitor": monitor, "config": cfg, "history": history, "bad_epochs": bad_epochs}
        if full and ema is not None:
            state["ema"] = ema.state_dict()
        if full:
            state.update(rng=continuation.capture(device), best_model=best_model, optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict() if scheduler is not None else None,
                         scaler=scaler.state_dict() if scaler is not None else None)
        return state

    # ---------------------------------------------------------------- loop
    epochs = int(cfg["training"]["epochs"])
    patience = int(cfg["training"].get("early_stopping_patience", 0) or 0)
    plot_every = max(1, int(cfg["training"].get("plot_every", 1)))
    for epoch in range(start_epoch, epochs + 1):
        if patience and bad_epochs >= patience:
            break
        epoch_start = time.monotonic()
        train_loader.sampler.set_epoch(epoch)
        tr = train_one_epoch(model, train_loader, criterion, targets, optimizer, scheduler, per_batch,
                             scaler, device, amp, cfg, epoch, ema=ema)
        res = run_inference(ema.module if ema is not None else model, val_loader, criterion, targets, device,
                            amp, desc=f"epoch {epoch:3d} [val]")
        val = compute_metrics(res, class_names, task)
        del res

        score = val.get(monitor_key, float("nan"))
        if scheduler is not None and not per_batch:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(score)
            else:
                scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        history.append(history_row(epoch, lr, tr, val))
        improved = is_better(score, best, monitor_mode)
        if improved:
            best, bad_epochs = score, 0
            best_model = checkpoint(epoch, full=False)
            best_model["model"] = {k: v.detach().cpu().clone() for k, v in best_model["model"].items()}
            best_model["history"] = list(history)
            save_checkpoint(best_model, run_dir / "best.pt")
        else:
            bad_epochs += 1
        history[-1]["epoch_seconds"] = time.monotonic() - epoch_start
        save_checkpoint(checkpoint(epoch, full=True), run_dir / "last.pt")
        write_history(history, run_dir)
        if epoch % plot_every == 0:
            plot_training_curves(history, run_dir / "training_curves.png")

        logger.info(
            f"epoch {epoch:3d} | train loss={tr['loss']:.4f} acc={tr['accuracy']:.4f} "
            f"({tr['graphs_per_sec']:.0f} graphs/s) | val {summary_line(val)} | lr={lr:.2e} "
            f"{memory_report(device)}{' *' if improved else ''}"
        )
        if patience and bad_epochs >= patience:
            logger.info(f"early stopping: no improvement of {monitor} for {patience} epochs")
            break
        if (continuation.stop or epoch == args.stop_after_epoch) and epoch < epochs:
            logger.info(f"Stopped at committed epoch {epoch}; continue with --resume")
            return

    plot_training_curves(history, run_dir / "training_curves.png")
    logger.info(f"best {monitor} = {best}")

    # ---------------------------------------------------------------- final evaluation
    best_path = run_dir / "best.pt"
    if not best_path.exists():
        logger.warning(f"no best.pt ({monitor} was never finite); evaluating last.pt")
        best_path = run_dir / "last.pt"
    best_ckpt = load_checkpoint(best_path)
    model.load_state_dict(best_ckpt["model"])
    logger.info(f"evaluating {best_path.name} (epoch {best_ckpt['epoch']})")
    del train_loader, train_store, best_ckpt  # free RAM before loading the evaluation splits
    splits = ["val"] + (["test"] if cfg["training"].get("evaluate_test_at_end", True) else [])
    for split in splits:
        evaluate_split(cfg, model, device, run_dir, split, logger)


if __name__ == "__main__":
    main()
