"""Training and inference loops (device-agnostic, AMP-aware, sync-free hot path)."""
from __future__ import annotations

import time

import numpy as np
import torch
from tqdm import tqdm

from .losses import batch_loss, triplet_decision
from .metrics import classification_metrics, event_accuracy
from .utils import autocast_ctx

MPS_EMPTY_CACHE_EVERY = 10


def release_cache(device, step: int, every: int) -> None:
    """Apple GPU (MPS): return cached blocks to the driver every `every` steps.

    Batch shapes change every step (variable graph / candidate counts), so MPS's caching
    allocator keeps adding differently sized blocks it rarely reuses; with the quadruplet
    head it reached >10 GB in ~100 steps and pushed a 16 GB Mac into swap. The cost of
    emptying it every 10 steps is ~15%. CUDA's allocator does not need this.
    """
    if every and device.type == "mps" and step % every == every - 1:
        torch.mps.empty_cache()


def train_one_epoch(model, loader, criterion, targets, optimizer, scheduler, per_batch_sched: bool,
                    scaler, device, amp: tuple, cfg: dict, epoch: int, ema=None) -> dict:
    """One pass over the training set. ema: optional torch AveragedModel updated after every step."""
    t = cfg["training"]
    accum = max(1, int(t.get("accumulate_steps", 1)))
    clip = t.get("grad_clip")
    log_every = max(1, int(t.get("log_every", 50)))
    empty_every = int(t.get("mps_empty_cache_every", MPS_EMPTY_CACHE_EVERY) or 0)
    amp_on, amp_dtype, _ = amp

    model.train()
    # Running sums stay on the device: no .item() (= no host sync) per step.
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.long)
    count = torch.zeros((), device=device, dtype=torch.long)
    node_correct = torch.zeros((), device=device, dtype=torch.long)  # triplet task: per-jet head
    node_count = torch.zeros((), device=device, dtype=torch.long)
    n_graphs, n_steps = 0, len(loader)
    t0 = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(loader, desc=f"epoch {epoch:3d} [train]", leave=False, dynamic_ncols=True)
    for step, b in enumerate(pbar):
        b = b.to(device, non_blocking=True)
        with autocast_ctx(device, amp_on, amp_dtype):
            out = model(b)
        loss, corr, nv, extra = batch_loss(out, b, criterion, targets)  # loss in fp32

        (scaler.scale(loss / accum) if scaler else loss / accum).backward()
        if (step + 1) % accum == 0 or step + 1 == n_steps:
            if scaler:
                scaler.unscale_(optimizer)
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip))
            if scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update_parameters(model)
            if scheduler is not None and per_batch_sched:
                scheduler.step()

        with torch.no_grad():
            loss_sum += loss.detach() * nv
            correct += corr
            count += nv
            if extra:
                node_correct += extra["node_correct"]
                node_count += extra["node_count"]
        n_graphs += b.num_graphs
        release_cache(device, step, empty_every)
        if step % log_every == 0:
            pbar.set_postfix(loss=f"{(loss_sum / count.clamp_min(1)).item():.4f}",
                             lr=f"{optimizer.param_groups[0]['lr']:.2e}")

    elapsed = time.perf_counter() - t0
    n = max(int(count.item()), 1)
    out = {"loss": float(loss_sum.item() / n), "accuracy": float(correct.item() / n)}
    if int(node_count.item()):  # triplet task: "accuracy" stays per-jet, the triplet one is separate
        out = {"loss": out["loss"], "accuracy": float(node_correct.item() / int(node_count.item())),
               "triplet_accuracy": out["accuracy"]}
    out.update(graphs_per_sec=n_graphs / max(elapsed, 1e-9), time=elapsed)
    return out


@torch.no_grad()
def run_inference(model, loader, criterion, targets, device, amp: tuple, desc: str = "eval") -> dict:
    """Collect probabilities, targets and the event index of every prediction."""
    amp_on, amp_dtype, _ = amp
    model.eval()
    probs, ys, events = [], [], []
    trip: dict[str, list] = {k: [] for k in ("graph", "local", "prob", "prob_true", "correct", "valid")}
    loss_sum = torch.zeros((), device=device)
    count = torch.zeros((), device=device, dtype=torch.long)
    for step, b in enumerate(tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)):
        release_cache(device, step, MPS_EMPTY_CACHE_EVERY)
        b = b.to(device, non_blocking=True)
        with autocast_ctx(device, amp_on, amp_dtype):
            out = model(b)
        logits = out["logits"].float()
        target = targets(b, out)
        if criterion is not None:
            loss, _, nv, extra = batch_loss(out, b, criterion, targets)
            loss_sum += torch.where(nv > 0, loss * nv, torch.zeros_like(loss))
        else:
            nv = (target >= 0).sum()
        count += nv
        probs.append(torch.softmax(logits, -1).cpu())
        ys.append(target.cpu())
        events.append(b.graph_index[out["pred_graph"]].cpu())
        if "triplet_logits" in out:
            dec = triplet_decision(out, targets.triplet(b, out))
            trip["graph"].append(b.graph_index.cpu())
            trip["local"].append(out["triplet_combos"][dec["c"]].cpu())
            trip["prob"].append(dec["p"].cpu())
            trip["prob_true"].append(dec["p_true"].cpu())
            for k in ("correct", "valid", "correct_base", "in_topk"):
                if k in dec:
                    trip.setdefault(k, []).append(dec[k].cpu())
    n = max(int(count.item()), 1)
    res = {
        "loss": float(loss_sum.item() / n) if criterion is not None else float("nan"),
        "probs": torch.cat(probs).numpy(),
        "y": torch.cat(ys).numpy(),
        "event": torch.cat(events).numpy(),
    }
    if trip["graph"]:
        res["triplet"] = {k: torch.cat(v).numpy() for k, v in trip.items()}
    return res


def compute_metrics(res: dict, class_names: list[str], task: str) -> dict:
    m = classification_metrics(res["y"], res["probs"], class_names)
    m["loss"] = res["loss"]
    if task != "graph" and len(res["y"]):
        m["event_accuracy"] = event_accuracy(res["y"], res["probs"].argmax(1), res["event"])
    if "triplet" in res:
        t = res["triplet"]
        v = t["valid"]
        m["triplet_accuracy"] = float(t["correct"][v].mean()) if v.any() else float("nan")
        if "in_topk" in t and v.any():  # reranker: base head alone, and the ceiling (truth in top k)
            m["triplet_accuracy_base"] = float(t["correct_base"][v].mean())
            m["rerank_recall"] = float(t["in_topk"][v].mean())
    return m


def history_row(epoch: int, lr: float, train: dict, val: dict) -> dict:
    row = {"epoch": epoch, "lr": lr}
    row.update({f"train_{k}": v for k, v in train.items()})
    for k in ("loss", "accuracy", "balanced_accuracy", "f1_macro", "auc_macro", "ap_macro", "event_accuracy",
              "triplet_accuracy", "triplet_accuracy_base", "rerank_recall"):
        if k in val:
            row[f"val_{k}"] = val[k]
    return row


MONITOR_KEYS = {
    "val_loss": ("loss", "min"),
    "val_acc": ("accuracy", "max"),
    "val_f1_macro": ("f1_macro", "max"),
    "val_auc_macro": ("auc_macro", "max"),
    "val_event_acc": ("event_accuracy", "max"),
    "val_triplet_acc": ("triplet_accuracy", "max"),
}


def is_better(value: float, best: float | None, mode: str) -> bool:
    if best is None or not np.isfinite(best):
        return np.isfinite(value)
    return value < best if mode == "min" else value > best
