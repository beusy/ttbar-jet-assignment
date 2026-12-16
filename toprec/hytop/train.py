"""Train two-stage HyTOP. Use python -m toprec.train for the published recipes."""
import argparse
import math
import time
from contextlib import nullcontext
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from .. import training
from ..loader import TARGET_PATHS
from ..metrics import hits, legal, require
from .data import batch, batch_rows, read_events
from .model import HyTOP, assignment_features, four_vectors, load_model, pair_features


def load_split(path):
    """(node features, jet counts, true jets [N, 4] as (b_had, q, q', b_lep) with q < q', jet mask, event ids)."""
    x, jets = read_events(path)
    with h5py.File(path, "r") as h5:
        truth = np.column_stack([h5["TARGETS/" + name][:] for name in TARGET_PATHS]).astype(np.int64)
        mask = h5["INPUTS/Jets/MASK"][:]
        ids = h5["META/source_uuid"][:], h5["META/source_entry"][:]
    require(legal(truth, mask).all(), f"{path}: some events are not fully matched")
    truth[:, 1:3].sort(axis=1)
    return x, jets, truth, mask, ids


def role_counts(jets):
    """Number of other jets, hadronic b, W and leptonic b jets."""
    events = len(jets)
    return np.array([jets.sum() - 4 * events, events, 2 * events, events], np.float64)


@torch.no_grad()
def fit_inputs(model, x, jets, size, seed, device, batches=50, rows=20_000):
    """Set the input scales and the first guess of the role head from the training events."""
    for j in range(38):      # the last three columns are the object type and keep their scale
        value = x[..., j][~np.isnan(x[..., j])].astype(np.float64)
        model.normalizer.mean[j], model.normalizer.std[j] = value.mean(), value.std(ddof=1)
    counts = role_counts(jets)
    model.role_head[-1].bias.copy_(torch.from_numpy(np.log(counts / counts.sum())))

    def sample(values):
        return values[torch.randperm(len(values), device=device)[:rows]].cpu()

    pairs, assignments = [], []
    for take in batch_rows(jets, size, np.random.default_rng(seed))[:batches]:
        nodes = torch.from_numpy(batch(x, jets, take)).to(device)
        p, d = four_vectors(nodes)
        present = ~nodes[..., 0].isnan()
        real = present[:, :, None] & present[:, None] & ~torch.eye(nodes.size(1), dtype=torch.bool, device=device)
        pairs.append(sample(pair_features(p, d)[real]))
        table, _, event, row = model.legal(nodes)
        assignments.append(sample(assignment_features(p, d, event, table[row])))
    model.edge_normalizer.fit(torch.cat(pairs))
    model.assignment_normalizer.fit(torch.cat(assignments))


def total_loss(out, x, truth, role_weight):
    """L1 (all assignments) + L2 (shortlist) + role loss + 0.5 * pair loss."""
    target = (out["table"] == truth[:, None]).all(-1).int().argmax(1)
    loss = F.cross_entropy(out["quick"], target)
    found = (out["shortlist"] == target[:, None]) & out["joint"].isfinite()
    kept = found.any(1)      # an event whose truth missed the shortlist adds nothing to L2
    second = F.cross_entropy(out["joint"], found.int().argmax(1).masked_fill(~kept, -1), ignore_index=-1,
                             reduction="sum")
    loss = loss + second / kept.sum().clamp_min(1)

    present = ~x[..., 0].isnan()
    role = torch.zeros(x.shape[:2], dtype=torch.long, device=x.device).scatter_(
        1, truth, torch.tensor([1, 2, 2, 3], device=x.device).expand(len(x), -1))
    role[:, -2:] = -1
    role[~present] = -1
    loss = loss + F.cross_entropy(out["roles"].float().flatten(0, 1), role.flatten(), role_weight, ignore_index=-1)

    # Pairs of nodes: both from the W, both from the hadronic top, leptonic b with the lepton.
    w, top, b_lep = role == 2, (role == 1) | (role == 2), role == 3
    lepton = torch.zeros_like(w)
    lepton[:, -2] = True
    relation = torch.stack((w[:, :, None] & w[:, None], top[:, :, None] & top[:, None],
                            b_lep[:, :, None] & lepton[:, None]), -1)
    once = (present[:, :, None] & present[:, None]).triu(1)      # the lepton comes after every jet
    pair = F.binary_cross_entropy_with_logits(out["pairs"][once].float(), relation[once].float())
    return loss + 0.5 * pair


def autocast(device):
    """Mixed precision on GPUs with bfloat16, full precision elsewhere."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def infer(model, split, role_weight, device, size):
    """(validation loss, best assignment, runner-up, their log probabilities) in file order."""
    x, jets, truth, _, _ = split
    model.eval()
    pred, runner = np.empty((2, *truth.shape), np.int64)
    scores, loss = np.empty((len(truth), 2), np.float32), 0.0
    for rows in batch_rows(jets, size):
        nodes = torch.from_numpy(batch(x, jets, rows)).to(device)
        with autocast(device):
            out = model(nodes)
        loss += total_loss(out, nodes, torch.from_numpy(truth[rows]).to(device), role_weight).item() * len(rows)
        top, rank = out["joint"].log_softmax(1).topk(2, 1)
        best = out["table"][out["shortlist"].gather(1, rank)].cpu().numpy()
        pred[rows], runner[rows], scores[rows] = best[:, 0], best[:, 1], top.cpu().numpy()
    return loss / len(truth), pred, runner, scores


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hdf5", type=Path, required=True, help="directory with train-000.h5 and validation-000.h5")
    ap.add_argument("--name", required=True, help="run directory name under --out")
    ap.add_argument("--out", type=Path, default="runs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=8, help="early stopping (epochs without a lower val loss)")
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--resume", action="store_true", help="resume a completed epoch")
    ap.add_argument("--stop-after-epoch", type=int, help="stop at this absolute epoch for replay checks")
    a = ap.parse_args()
    training.install_signals()

    run = a.out / a.name
    if a.resume != (run / "last.pt").exists():
        raise ValueError("--resume must match the presence of last.pt")
    log = training.setup_logger(run, "hytop")
    device = training.get_device(a.device)
    training.set_seed(a.seed)
    train, val = (load_split(a.hdf5 / f"{name}-000.h5") for name in ("train", "validation"))
    x, jets, truth = train[:3]
    log.info(f"{len(jets):,} training and {len(val[1]):,} validation events, {device}")

    model = HyTOP().to(device)
    log.info(f"two-stage HyTOP, {training.count_parameters(model):,} parameters")
    if not a.resume:
        training.atomic_json({k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, run / "args.json")
        fit_inputs(model, x, jets, a.batch_size, a.seed, device)
    counts = role_counts(jets)
    weight = np.sqrt(counts.sum() / counts)
    role_weight = torch.tensor(weight / (weight * counts / counts.sum()).sum(), dtype=torch.float32, device=device)

    opt = training.build_optimizer(model, a.lr, a.weight_decay, device)
    sched = training.build_scheduler(opt, a.lr, a.epochs, len(jets) // a.batch_size)
    ema = training.build_ema(model, a.ema_decay)
    best, bad, history, best_weights = math.inf, 0, [], None
    if a.resume:
        history, best_weights, best, bad = training.restore(run, a, model, ema, opt, sched)
        training.save_checkpoint(best_weights, run / "best.pt")
        log.info(f"resuming after epoch {len(history)}")

    for epoch in range(len(history) + 1, a.epochs + 1):
        if bad >= a.patience:
            break
        model.train()
        start, total, seen = time.time(), torch.zeros((), device=device), 0
        for rows in batch_rows(jets, a.batch_size, np.random.default_rng(a.seed + epoch)):
            nodes = torch.from_numpy(batch(x, jets, rows)).to(device, non_blocking=True)
            with autocast(device):
                out = model(nodes)
            loss = total_loss(out, nodes, torch.from_numpy(truth[rows]).to(device, non_blocking=True), role_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ema.update_parameters(model)
            total += loss.detach() * len(rows)
            seen += len(rows)
        train_loss, seconds = total.item() / seen, time.time() - start
        val_loss, pred, _, _ = infer(ema.module, val, role_weight, device, a.batch_size)
        full = hits(pred, val[2], val[3])[1]["full_assignment"].mean()
        improved = val_loss < best
        if improved:
            best, bad = val_loss, 0
            best_weights = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}
            training.save_checkpoint(best_weights, run / "best.pt")
        else:
            bad += 1
        history.append({"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": train_loss, "val_loss": val_loss,
                        "val_full_event": float(full), "train_seconds": seconds, "epoch_seconds": time.time() - start})
        training.checkpoint(run, a, model, ema, opt, sched, history, best_weights, best, bad)
        training.atomic_json(history, run / "history.json")
        log.info(f"epoch {epoch:3d} | train loss {train_loss:.4f} ({seen / seconds:.0f} events/s) | val loss "
                 f"{val_loss:.4f} full event {100 * full:.2f}%{' *' if improved else ''}")
        if (training.stop_requested or epoch == a.stop_after_epoch) and epoch < a.epochs and bad < a.patience:
            log.info(f"stopped at committed epoch {epoch}; resume from last.pt")
            return

    loss, pred, runner, scores = infer(load_model(run / "best.pt").to(device), val, role_weight, device, a.batch_size)
    out = run / "eval_val"
    out.mkdir(exist_ok=True)
    training.predictions(out / "assignments.npz", val[4], pred, runner, scores)
    rates = {name: float(hit.mean()) for name, hit in hits(pred, val[2], val[3])[1].items()}
    training.atomic_json({"split": "val", "events": len(pred), "loss": loss} | rates, out / "metrics.json")
    log.info(f"[val] full event {100 * rates['full_assignment']:.2f}%, hadronic top {100 * rates['hadronic_top']:.2f}%, "
             f"W pair {100 * rates['W_pair']:.2f}%, leptonic b {100 * rates['leptonic_b']:.2f}%")


if __name__ == "__main__":
    main()
