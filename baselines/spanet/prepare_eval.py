"""Create evaluation features using frozen 800k statistics and the group’s original CSR reader."""

import argparse
import json
import logging
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import yaml
from prepare import CSR, HERE, ROOT, convert

sys.path.insert(0, str(ROOT))
from toprec.hytop.data.convert import convert_split


def prepare_split(source, out, split, n):
    cfg = yaml.safe_load((CSR / "config.yaml").read_text())
    cfg["data"]["val_files"] = [str(source.resolve())]
    cfg["data"]["chunk_size"] = 4096
    inputs = yaml.safe_load((HERE / "event.yaml").read_text())["INPUTS"]
    stats = json.loads((CSR / "stats.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in (split + ".h5", split + "_keys.h5")):
        raise FileExistsError(out / split)
    with TemporaryDirectory(dir=out) as tmp:
        cache = Path(tmp) / "csr"
        convert_split(cfg, "val", cache, False, logging.getLogger())
        return convert(
            split,
            n,
            inputs,
            stats,
            cfg["preprocessing"]["clip"],
            raw_path=source,
            cache_path=cache,
            out_dir=out,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--split", required=True, choices=["train", "val", "full_validation", "official_test"])
    a = p.parse_args()
    counts = {"train": 800000, "val": 60000, "full_validation": 100000, "official_test": 100000}
    result = prepare_split(a.raw, a.out, a.split, counts[a.split])
    print(json.dumps(result, indent=2))
