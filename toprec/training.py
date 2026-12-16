"""Shared by both trainers: device setup, optimizer, logging, resumable checkpoints and saved predictions."""
import json
import logging
import math
import os
import random
import signal
import sys
from pathlib import Path

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn


stop_requested = False


def request_stop(signum, frame):
    global stop_requested
    stop_requested = True


def install_signals():
    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(name):
    """Set up the named device. "auto" takes CUDA, then Apple MPS, then the CPU."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but unavailable")
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    elif device.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 1)
    return device


def setup_logger(run, name):
    run.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(run / "log.txt")):
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
    return logger


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def build_optimizer(model, lr, weight_decay, device):
    """AdamW without weight decay on biases and normalisation weights."""
    params = list(model.parameters())
    groups = [{"params": [p for p in params if p.ndim > 1], "weight_decay": weight_decay},
              {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, fused=device.type == "cuda")


def build_scheduler(opt, lr, epochs, steps_per_epoch, min_lr=1e-6):
    """One linear warm-up epoch, then a cosine from lr to min_lr. Step it once per batch."""
    total, floor = epochs * steps_per_epoch, min_lr / lr

    def factor(step):
        if step < steps_per_epoch:
            return (step + 1) / steps_per_epoch
        progress = min(1.0, (step - steps_per_epoch) / max(1, total - steps_per_epoch))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


def build_ema(model, decay):
    # use_buffers=False: buffers are copied. An average would corrupt the integer index tables.
    return AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(decay), use_buffers=False)


def signature(args):
    return {k: getattr(args, k, None) for k in (
        "seed", "lr", "weight_decay", "batch_size", "epochs", "patience", "ema_decay", "ple_bins",
    )}


def save_checkpoint(state, path):
    """Replace the file only after the new one is complete."""
    tmp = Path(str(path) + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def checkpoint(run, args, model, ema, opt, sched, history, best_weights, best, bad, rng=None):
    """Everything a resumed run needs. rng is a batch generator that lives longer than one epoch."""
    state = {
        "signature": signature(args), "model": model.state_dict(), "ema": ema.state_dict(),
        "opt": opt.state_dict(), "sched": sched.state_dict(), "history": history,
        "best_weights": best_weights, "best": best, "bad": bad,
        "batch_rng": rng.bit_generator.state if rng is not None else None,
        "numpy_rng": np.random.get_state(), "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else [],
    }
    save_checkpoint(state, run / "last.pt")


def restore(run, args, model, ema, opt, sched, rng=None):
    state = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    if state["signature"] != signature(args):
        raise ValueError("training settings changed since the checkpoint")
    model.load_state_dict(state["model"])
    ema.load_state_dict(state["ema"])
    opt.load_state_dict(state["opt"])
    sched.load_state_dict(state["sched"])
    if rng is not None:
        rng.bit_generator.state = state["batch_rng"]
    np.random.set_state(state["numpy_rng"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["history"], state["best_weights"], state["best"], state["bad"]


def atomic_json(data, path):
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w") as file:
        json.dump(data, file, indent=1)
    os.replace(tmp, path)


def predictions(path, ids, pred, runner, scores):
    tmp = Path(str(path) + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, pred=pred.astype(np.int8), runner_up=runner.astype(np.int8),
                            log_probability=scores, source_uuid=ids[0], source_entry=ids[1])
    os.replace(tmp, path)
