"""Preserve run state consumed by stochastic training and EMA at epoch boundaries."""
import random
import signal

import numpy as np
import torch

stop = False


def interrupt(signum, frame):
    global stop
    stop = True


def install():
    signal.signal(signal.SIGUSR1, interrupt)
    signal.signal(signal.SIGTERM, interrupt)


def capture(device):
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if device.type == "cuda" else [])


def restore(state):
    python, numpy, cpu, cuda = state
    random.setstate(python)
    np.random.set_state(numpy)
    torch.set_rng_state(cpu)
    if cuda:
        torch.cuda.set_rng_state_all(cuda)
