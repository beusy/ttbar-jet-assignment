"""Train one published graph recipe on the original training and selection splits."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import h5py

from .metrics import read_open

REPO = Path(__file__).resolve().parents[1]
MEMBERS = REPO / "checkpoints"


def run(module, *args):
    subprocess.run([sys.executable, "-m", module, *map(str, args)], check=True, cwd=REPO)


def train(args):
    data = args.hdf5.resolve()
    out = args.out.resolve()
    if any(folder == out or folder in out.parents for folder in (MEMBERS, REPO / "results")):
        raise ValueError("Choose a separate output location for retraining")
    read_open(data / "validation-000.h5")
    with (data / "train-000.h5").open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != "c0529c887b619992d03bf8ec454beaef18be0a80cb7ac66c2636ffd625fe3df2":
        raise ValueError("Training shard differs from the release")
    with h5py.File(data / "train-000.h5") as shard:
        assert len(shard["INPUTS/Jets/MASK"]) == 800000
    out.mkdir(exist_ok=True, parents=True)
    source = MEMBERS / args.name
    seed_dir = out / args.name.replace("/", "-")
    if seed_dir.exists() and not args.resume:
        raise ValueError("Output run already exists. Use --resume or another output directory.")
    recipe = json.loads((source / "args.json").read_text())
    opts = ["--hdf5", data, "--out", out, "--name", seed_dir.name]
    fields = ["seed", "lr", "weight_decay", "batch_size", "epochs", "patience", "ema_decay", "device"]
    if args.name.startswith("hytop/"):
        module = "toprec.hytop.train"
    else:
        module = "toprec.merged_graph.train"
        fields += ["ple_bins", "workers"]
        opts += ["--splits", "val"]
    for field in fields:
        opts += ["--" + field.replace("_", "-"), recipe[field]]
    run(module, *opts, *(["--resume"] if args.resume else []))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "name", choices=sorted(str(p.parent.relative_to(MEMBERS)) for p in MEMBERS.glob("*/*/best.pt"))
    )
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    train(parser.parse_args())
