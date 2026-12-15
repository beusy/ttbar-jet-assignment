"""Evaluate the frozen pair-update graph on a TT2Q release shard."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import h5py
import numpy as np
import torch

from .features import batch, read_block, topology
from .model import from_state_dict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHECKPOINT = ROOT / "checkpoints/binned/42"
from ..loader import TARGET_PATHS, assignment_accuracy


def load_features(build_dir):
    library = Path(build_dir) / "physical.so"
    compiler = [os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-fPIC"]
    if sys.platform == "darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        compiler += ["-isysroot", sdk, "-isystem", str(Path(sdk) / "usr/include/c++/v1"), "-dynamiclib"]
    else:
        compiler.append("-shared")
    subprocess.run([*compiler, str(HERE / "physical.cpp"), "-o", str(library)], check=True)
    prepare = ctypes.CDLL(str(library)).prepare
    prepare.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 12
    prepare.restype = ctypes.c_int
    return prepare


@torch.inference_mode()
def predict(h5, model, normalizer, native):
    size = len(h5["INPUTS/Jets/MASK"])
    predicted = np.empty((size, 4), dtype=np.int8)
    for start in range(0, size, 4096):
        raw = read_block(h5, slice(start, min(start + 4096, size)))
        counts = raw["mask"].sum(axis=1)
        for n in np.unique(counts):
            group = np.flatnonzero(counts == n)
            for offset in range(0, len(group), 128):
                rows = group[offset:offset + 128]
                inputs = batch(raw, int(n), rows, normalizer, native)
                scores = model(*(torch.from_numpy(x) for x in inputs))
                if not torch.isfinite(scores).all():
                    raise ValueError("Non-finite assignment score")
                winners = scores.log_softmax(1).argmax(1).numpy()
                predicted[start + rows] = topology(int(n))[winners]
    return predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("--predictions", type=Path, help="Save assignments with source UUID and entry")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT,
                        help="directory with best.pt and normalizer.npy (default: the frozen release)")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = from_state_dict(torch.load(args.checkpoint / "best.pt", map_location="cpu", weights_only=True)).eval()
    norm = np.load(args.checkpoint / "normalizer.npy", allow_pickle=False)
    if norm.shape != (126,) or norm.dtype != np.float64 or not norm.flags.c_contiguous:
        raise ValueError("Invalid feature normalizer")
    with h5py.File(args.shard, "r") as h5, tempfile.TemporaryDirectory() as build_dir:
        assignments = predict(h5, model, norm, load_features(build_dir))
        if args.predictions is not None:
            np.savez_compressed(args.predictions, source_uuid=h5["META/source_uuid"][:],
                                source_entry=h5["META/source_entry"][:], pred=assignments)
        truth = np.column_stack([h5["TARGETS/" + name][:] for name in TARGET_PATHS])
        metrics = assignment_accuracy(assignments, truth, h5["INPUTS/Jets/MASK"][:])
        metrics["hadronic_b"] = float((assignments[:, 0] == truth[:, 0]).mean())
        metrics["leptonic_b"] = float((assignments[:, 3] == truth[:, 3]).mean())
        print(json.dumps({"events": len(truth), **metrics}, indent=2))


if __name__ == "__main__":
    main()
