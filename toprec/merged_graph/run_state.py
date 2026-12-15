"""Epoch-boundary state and keyed top-two predictions."""
import json
import os
import random
import signal
from pathlib import Path

import numpy as np
import torch

from ..hytop.utils import save_checkpoint


stop_requested = False


def request_stop(signum, frame):
    global stop_requested
    stop_requested = True


def install_signals():
    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)


def signature(args):
    return {k: getattr(args, k) for k in (
        "seed", "lr", "weight_decay", "batch_size", "epochs", "patience", "ema_decay",
        "pairwise", "ablate", "ple_bins",
    )}


def checkpoint(run, args, model, ema, opt, sched, rng, history, best_weights, best, bad):
    state = {
        "signature": signature(args), "model": model.state_dict(), "ema": ema.state_dict(),
        "opt": opt.state_dict(), "sched": sched.state_dict(), "history": history,
        "best_weights": best_weights, "best": best, "bad": bad,
        "batch_rng": rng.bit_generator.state, "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else [],
    }
    save_checkpoint(state, run / "last.pt")


def restore(run, args, model, ema, opt, sched, rng):
    state = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    if state["signature"] != signature(args):
        raise ValueError("training settings changed since the checkpoint")
    model.load_state_dict(state["model"])
    ema.load_state_dict(state["ema"])
    opt.load_state_dict(state["opt"])
    sched.load_state_dict(state["sched"])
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
