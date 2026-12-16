"""Create the SPA-Net input file of one split with the frozen 800k statistics."""

import argparse
import json
from pathlib import Path

import yaml
from prepare import HERE, convert


def prepare_split(source, out, split, n):
    inputs = yaml.safe_load((HERE / "event.yaml").read_text())["INPUTS"]
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in (split + ".h5", split + "_keys.h5")):
        raise FileExistsError(out / split)
    return convert(split, n, inputs, raw_path=source, out_dir=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--split", required=True, choices=["train", "val", "full_validation", "official_test"])
    a = p.parse_args()
    counts = {"train": 800000, "val": 60000, "full_validation": 100000, "official_test": 100000}
    result = prepare_split(a.raw, a.out, a.split, counts[a.split])
    print(json.dumps(result, indent=2))
