"""Train the merged graph. Use python -m toprec.train for the published recipes."""
import argparse
import itertools
import math
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from ..hytop.train import build_optimizer, build_scheduler
from ..hytop.utils import configure_backends, count_parameters, get_device, set_seed, setup_logger

from . import run_state
from ..hytop.utils import save_checkpoint
from .evaluate import TARGET_PATHS, assignment_accuracy, load_features
from .features import batch, read_block, topology
from .model import ABLATIONS, PLE_COLS, MergedGraph, from_state_dict

FILES = {"train": "train-000.h5", "val": "validation-000.h5", "test": "test-000.h5"}
BLOCKS = (22, 7, 6, 22, 6)   # standardised inputs of physical.cpp per jet, event, edge, H and L candidate


def pack_norm(means, scales):
    """physical.cpp's normalizer layout: mean then scale of each block, blocks in BLOCKS order."""
    return np.ascontiguousarray(np.concatenate([a for m, s in zip(means, scales) for a in (m, s)]), dtype=np.float64)


def assignment_index(target, n):
    """Position of each true (b_had, q, q', b_lep) in topology(n), the order of the model's scores."""
    topo = topology(n)
    lut = np.full((n,) * 4, -1, np.int64)
    k = np.arange(len(topo))
    lut[topo[:, 0], topo[:, 1], topo[:, 2], topo[:, 3]] = k
    lut[topo[:, 0], topo[:, 2], topo[:, 1], topo[:, 3]] = k   # the W jets are unordered
    idx = lut[tuple(target.T)]
    assert (idx >= 0).all(), "a true assignment uses one jet twice"
    return idx


def load_split(path):
    """(raw inputs of every event, true jet indices [N, 4], true assignment index [N], {jet count: rows})."""
    with h5py.File(path, "r") as h5:
        raw = read_block(h5, slice(0, len(h5["INPUTS/Jets/MASK"])))
        target = np.column_stack([h5["TARGETS/" + t][:] for t in TARGET_PATHS]).astype(np.int64)
    nj = raw["mask"].sum(1)
    bad = ~((target >= 0) & (target < nj[:, None])).all(1)
    assert not bad.any(), f"{path}: {bad.sum()} events are not fully matched"
    label, groups = np.empty(len(nj), np.int64), {}
    for n in np.unique(nj):
        rows = np.flatnonzero(nj == n)
        label[rows], groups[int(n)] = assignment_index(target[rows], int(n)), rows
    return raw, target, label, groups


def fit_normalizer(raw, groups, native, chunk=4096):
    """Mean and standard deviation of every standardised input over the given events. physical.cpp is run with
    mean 0 and scale 1e3, so its clip at +-5 never acts and the input is 1e3 x its output. Invalid tagger
    entries (written as 0) and the empty self edges are left out."""
    big = 1e3
    probe = pack_norm([np.zeros(b) for b in BLOCKS], [np.full(b, big) for b in BLOCKS])
    s1, s2, cnt = ([np.zeros(b) for b in BLOCKS] for _ in range(3))
    for n, rows in groups.items():
        off = ~np.eye(n, dtype=bool)
        for i in range(0, len(rows), chunk):
            jets, event, edge, h, l = batch(raw, n, rows[i:i + chunk], probe, native)
            jets = jets.reshape(-1, jets.shape[-1])
            jet_valid = np.concatenate([np.ones((len(jets), 5), bool), jets[:, 22:39] > 0.5], 1)
            for k, (x, w) in enumerate(((jets[:, :22], jet_valid), (event, None), (edge[:, off].reshape(-1, 6), None),
                                        (h.reshape(-1, 22), None), (l.reshape(-1, 6), None))):
                x = x.astype(np.float64) * big
                w = np.ones(x.shape, bool) if w is None else w
                s1[k] += np.where(w, x, 0).sum(0)
                s2[k] += np.where(w, x * x, 0).sum(0)
                cnt[k] += w.sum(0)
    mean = [a / c for a, c in zip(s1, cnt)]
    std = [np.sqrt(np.maximum(b / c - m * m, 0)) for b, c, m in zip(s2, cnt, mean)]
    # The 4 W-candidate tag-validity flags are 1 for nearly every candidate (5 of 3.9M training jets lack the
    # tags); like the released normalizer, such inputs keep scale 1.
    return pack_norm(mean, [np.where(s > 1e-2, s, 1.0) for s in std])


def ple_edges(split, norm, native, bins):
    """[len(PLE_COLS), bins + 1]: quantiles 0, 1/bins, ..., 1 of the scaled jet inputs over all training jets."""
    raw, _, _, groups = split
    x = np.concatenate([batch(raw, n, rows, norm, native)[0].reshape(-1, 54)[:, PLE_COLS] for n, rows in groups.items()])
    return np.quantile(x, np.linspace(0, 1, bins + 1), axis=0).T


def batches_of(groups, size, rng=None):
    """[(jet count, rows)]: shuffled within each jet count and then in batch order when rng is given."""
    out = []
    for n, rows in groups.items():
        rows = rng.permutation(rows) if rng is not None else rows
        out += [(n, rows[i:i + size]) for i in range(0, len(rows), size)]
    return [out[i] for i in rng.permutation(len(out))] if rng is not None else out


def stream(split, plan, norm, native, workers):
    """Yields (n, rows, inputs, label) in plan order. physical.cpp runs in worker threads (ctypes releases the GIL)."""
    raw, _, label, _ = split

    def make(b):
        n, rows = b
        return n, rows, batch(raw, n, rows, norm, native), label[rows]

    it = iter(plan)
    with ThreadPoolExecutor(workers) as ex:
        queue = deque(ex.submit(make, b) for b in itertools.islice(it, 2 * workers))
        while queue:
            yield queue.popleft().result()
            nxt = next(it, None)
            if nxt is not None:
                queue.append(ex.submit(make, nxt))


def on(device, arrays):
    return [torch.from_numpy(a).to(device, non_blocking=True) for a in arrays]


@torch.no_grad()
def infer(model, split, norm, native, device, size, workers):
    """(mean cross-entropy, decoded assignment [N, 4] in file row order)."""
    model.eval()
    pred, loss = np.full((len(split[2]), 4), -1, np.int64), 0.0
    runner = np.empty_like(pred)
    scores = np.empty((len(pred), 2), np.float32)
    for n, rows, x, y in stream(split, batches_of(split[3], size), norm, native, workers):
        s = model(*on(device, x))
        loss += F.cross_entropy(s, torch.from_numpy(y).to(device), reduction="sum").item()
        first = s.argmax(1, keepdim=True)
        logp = s.log_softmax(1)
        top = logp.gather(1, first)
        s.scatter_(1, first, -torch.inf)
        second = s.argmax(1, keepdim=True)
        indices = torch.cat((first, second), 1).cpu().numpy()
        pred[rows], runner[rows] = topology(n)[indices[:, 0]], topology(n)[indices[:, 1]]
        scores[rows] = torch.cat((top, logp.gather(1, second)), 1).cpu().numpy()
    return loss / len(pred), pred, runner, scores


def summary(pred, split):
    raw, target, _, _ = split
    m = assignment_accuracy(pred, target, raw["mask"])
    m["hadronic_b"] = float((pred[:, 0] == target[:, 0]).mean())
    m["leptonic_b"] = float((pred[:, 3] == target[:, 3]).mean())
    nj, full = raw["mask"].sum(1), (pred[:, 0] == target[:, 0]) & (pred[:, 3] == target[:, 3]) & (
        np.sort(pred[:, 1:3], 1) == np.sort(target[:, 1:3], 1)).all(1)
    assert math.isclose(full.mean(), m["full_assignment"]), "full-event count disagrees with assignment_accuracy"
    m["full_by_jets"] = {k: float(full[sel].mean()) for k, sel in
                         (("4", nj == 4), ("5", nj == 5), ("6", nj == 6), (">=7", nj >= 7)) if sel.any()}
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hdf5", required=True, help="directory with train-000.h5, validation-000.h5, test-000.h5")
    ap.add_argument("--name", required=True, help="run directory name under --out")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=8, help="early stopping (epochs without a lower val loss)")
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"],
                    help="splits evaluated with the best checkpoint at the end")
    ap.add_argument("--eval-only", action="store_true", help="evaluate runs/<name> without training")
    ap.add_argument("--pairwise", action="store_true", help="add the links of the leptonic b to each hadronic "
                    "jet (model.py); --eval-only takes this from the checkpoint")
    ap.add_argument("--ablate", nargs="*", default=[], choices=ABLATIONS,
                    help="remove inputs or shrink H (model.py ABLATIONS); saved in the checkpoint")
    ap.add_argument("--ple-bins", type=int, default=0, help="add bin codes of the jet inputs with this many "
                    "training-quantile bins (model.py bin_codes); saved in the checkpoint")
    ap.add_argument("--workers", type=int, default=4, help="threads computing the inputs")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--resume", action="store_true", help="resume a completed epoch")
    ap.add_argument("--stop-after-epoch", type=int, help="stop at this absolute epoch for replay checks")
    a = ap.parse_args()
    if a.splits != ["val"]:
        ap.error("this campaign uses --splits val")
    run_state.install_signals()

    run, h5dir = Path(a.out) / a.name, Path(a.hdf5)
    log = setup_logger(run, name="merged_graph")
    device = get_device(a.device)
    if a.device == "cuda" and device.type != "cuda":
        raise RuntimeError("CUDA was requested but unavailable")
    configure_backends(device)
    set_seed(a.seed)
    build = tempfile.TemporaryDirectory()
    native = load_features(build.name)
    model = MergedGraph(pairwise=a.pairwise, ablate=a.ablate, ple_bins=a.ple_bins).to(device)
    log.info(f"merged graph{' + pairwise links' if a.pairwise else ''}{' ablate ' + ','.join(a.ablate) if a.ablate else ''}"
             f"{f' + {a.ple_bins}-bin codes' if a.ple_bins else ''}, "
             f"{count_parameters(model):,} parameters, {device}")
    splits = {}

    if not a.eval_only:
        if a.resume != (run / "last.pt").exists():
            raise ValueError("--resume must match the presence of last.pt")
        if not a.resume:
            run_state.atomic_json(vars(a), run / "args.json")
        rng = np.random.default_rng(a.seed)
        t0 = time.time()
        splits["train"], splits["val"] = (load_split(h5dir / FILES[s]) for s in ("train", "val"))
        with h5py.File(h5dir / FILES["val"], "r") as h5:
            val_ids = h5["META/source_uuid"][:], h5["META/source_entry"][:]
        if a.resume:
            norm = np.load(run / "normalizer.npy")
        else:
            norm = fit_normalizer(splits["train"][0], splits["train"][3], native)
            np.save(run / "normalizer.npy", norm)
        if a.ple_bins and not a.resume:   # before the EMA copy below, which keeps the buffers it starts with
            model.ple_edges.copy_(torch.from_numpy(ple_edges(splits["train"], norm, native, a.ple_bins)))
        log.info(f"{len(splits['train'][2]):,} training and {len(splits['val'][2]):,} validation events; "
                 f"input scaling fitted on the training events ({time.time() - t0:.0f} s)")
        cfg = {"training": {"optimizer": "adamw", "lr": a.lr, "weight_decay": a.weight_decay, "epochs": a.epochs,
                            "scheduler": "cosine", "warmup_epochs": 1, "min_lr": 1e-6}}
        opt = build_optimizer(model, cfg, device)
        sched, per_step = build_scheduler(opt, cfg, len(batches_of(splits["train"][3], a.batch_size)), "min")
        assert per_step
        # use_buffers=False: the only buffers are the integer index tables, which an EMA would corrupt.
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(a.ema_decay), use_buffers=False)
        best, bad, history = math.inf, 0, []
        best_weights = None
        if a.resume:
            history, best_weights, best, bad = run_state.restore(run, a, model, ema, opt, sched, rng)
            save_checkpoint(best_weights, run / "best.pt")
            run_state.atomic_json(history, run / "history.json")
            log.info(f"resuming after epoch {len(history)}")
        for epoch in range(len(history) + 1, a.epochs + 1):
            if bad >= a.patience:
                break
            model.train()
            t0, total, seen = time.time(), torch.zeros((), device=device), 0
            for n, rows, x, y in stream(splits["train"], batches_of(splits["train"][3], a.batch_size, rng),
                                        norm, native, a.workers):
                loss = F.cross_entropy(model(*on(device, x)), torch.from_numpy(y).to(device))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                ema.update_parameters(model)
                total += loss.detach() * len(rows)
                seen += len(rows)
            train_loss, t_train = total.item() / seen, time.time() - t0
            val_loss, pred, runner, scores = infer(ema.module, splits["val"], norm, native, device, a.batch_size, a.workers)
            val_full = assignment_accuracy(pred, splits["val"][1], splits["val"][0]["mask"])["full_assignment"]
            improved = val_loss < best
            if improved:
                best, bad = val_loss, 0
                best_weights = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}
            else:
                bad += 1
            history.append({"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": train_loss,
                            "val_loss": val_loss, "val_full_event": val_full, "train_seconds": t_train})
            history[-1]["epoch_seconds"] = time.time() - t0
            run_state.checkpoint(run, a, model, ema, opt, sched, rng, history, best_weights, best, bad)
            if improved:
                save_checkpoint(best_weights, run / "best.pt")
                out = run / "eval_val"
                out.mkdir(exist_ok=True)
                run_state.predictions(out / "assignments.npz", val_ids, pred, runner, scores)
                result = {"split": "val", "events": len(pred), "loss": val_loss} | summary(pred, splits["val"])
                run_state.atomic_json(result, out / "metrics.json")
            run_state.atomic_json(history, run / "history.json")
            log.info(f"epoch {epoch:3d} | train loss {train_loss:.4f} ({seen / t_train:.0f} events/s) | val loss "
                     f"{val_loss:.4f} full event {100 * val_full:.2f}% | lr {history[-1]['lr']:.2e}"
                     f"{' *' if improved else ''}")
            if (run_state.stop_requested or epoch == a.stop_after_epoch) and epoch < a.epochs and bad < a.patience:
                log.info(f"stopped at committed epoch {epoch}; resume from last.pt")
                return
            if bad >= a.patience:
                log.info(f"early stopping: no lower validation loss for {a.patience} epochs")
                break

    model = from_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True)).to(device)
    norm = np.load(run / "normalizer.npy")
    for s in a.splits:
        data = splits.get(s) or load_split(h5dir / FILES[s])
        loss, pred, runner, scores = infer(model, data, norm, native, device, a.batch_size, a.workers)
        m = {"split": s, "events": len(pred), "loss": loss} | summary(pred, data)
        out = run / f"eval_{s}"
        out.mkdir(exist_ok=True)
        with h5py.File(h5dir / FILES[s], "r") as h5:
            ids = h5["META/source_uuid"][:], h5["META/source_entry"][:]
        run_state.predictions(out / "assignments.npz", ids, pred, runner, scores)
        run_state.atomic_json(m, out / "metrics.json")
        log.info(f"[{s}] full event {100 * m['full_assignment']:.2f}%, hadronic top {100 * m['hadronic_top']:.2f}%, "
                 f"W pair {100 * m['W_pair']:.2f}%, b_lep {100 * m['leptonic_b']:.2f}% ({len(pred):,} events)")


if __name__ == "__main__":
    main()
