"""Score predictions from frozen models by physical event identity on one release split."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from .metrics import (
    read_open,
    DRAWS,
    SEED,
    TARGET_PATHS,
    keys,
    legal,
    read_prediction,
    require,
    sorted_keys,
    summarize,
)


REPO = Path(__file__).resolve().parents[1]


def digest(key):
    _, ordered = sorted_keys(key)
    return hashlib.sha256(ordered.astype("<u8").tobytes()).hexdigest()


def validation_cohorts(key):
    rows = np.load(REPO / "data/open_rows.npy")
    manifest = json.loads((REPO / "data/manifest.json").read_text())
    # The published selection manifest identifies only the open rows.
    manifest["closed"] = {
        "sorted_physical_keys_sha256": "a72bb110e3dd35b43c88ad24344a89b55c348cdd1fe9364c6fb7e9a7a5afe148"
    }
    opened = np.zeros(len(key), bool)
    opened[rows] = True
    for subset, name in ((opened, "open"), (~opened, "closed")):
        require(
            digest(key[subset]) == manifest[name]["sorted_physical_keys_sha256"], f"Unexpected {name} roster"
        )
    return {"open_60000": opened, "remaining_40000": ~opened}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hdf5", type=Path, required=True)
    ap.add_argument("--split", choices=("selection", "validation", "test"), required=True)
    ap.add_argument("--prediction", nargs=2, action="append", metavar=("MODEL", "KEYED_NPZ"))
    ap.add_argument("--reference", default="mixed", help="Report changes from each other model to this one")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not args.prediction:
        base = REPO / "results" / args.split
        args.prediction = [
            (tag, base / (filename + ".npz"))
            for tag, filename in [
                ("mixed", "mixed"),
                ("graph42", "bins42"),
                ("slim42", "slim42"),
                ("HyPER", "hyper"),
                ("SPA-Net", "spanet"),
            ]
        ]
        if args.split == "selection":
            args.prediction = [(name, base / (name + ".npz")) for name in ("mixed", "binned", "hytop")]
    if args.out.exists():
        ap.error("Choose a new output file.")
    release_digest = None
    if args.split in ("validation", "test"):
        release = REPO / "data/SHA256SUMS"
        digests = {name: val for val, name in (line.split() for line in release.read_text().splitlines())}
        with args.hdf5.open("rb") as src:
            release_digest = hashlib.file_digest(src, "sha256").hexdigest()
        require(release_digest == digests[f"hdf5/{args.split}-000.h5"], "Official shard checksum differs")
        with h5py.File(args.hdf5, "r") as f:
            key = keys(f["META/source_uuid"][:], f["META/source_entry"][:])
            mask = f["INPUTS/Jets/MASK"][:]
            truth = np.column_stack([f["TARGETS/" + s][:] for s in TARGET_PATHS])
    else:
        key, mask, truth, _ = read_open(args.hdf5)
    require(
        mask.dtype == bool and mask.shape == (len(key), 10) and legal(truth, mask).all(),
        "Invalid release targets or mask",
    )
    if args.split in ("validation", "test"):
        require(len(key) == 100000, "Official split must have exactly 100,000 events")
    groups = {"all": np.ones(len(key), bool)}
    if args.split == "validation":
        groups.update(validation_cohorts(key))
    files, score = {}, {}
    for name, filename in args.prediction:
        require(name not in files, f"Duplicate model: {name}")
        files[name], score[name] = read_prediction(Path(filename), key, truth, mask)
        if isinstance(filename, Path):
            files[name]["path"] = str(filename.relative_to(REPO / "results"))
    require(args.reference in score, "Reference model missing")
    data = {
        "split": args.split,
        "release_file_sha256": release_digest,
        "sorted_keys_sha256": digest(key),
        "rows": len(key),
        "files": files,
        "decoder_check": {name: f["invalid_winners"] for name, f in files.items()},
        "interval": {"level": 0.95, "unit": "production source UUID", "bootstrap_draws": DRAWS, "seed": SEED},
        "reference": args.reference,
        "cohorts": {},
    }
    for cohort, take in groups.items():
        outcomes = {name: {m: v[take] for m, v in result.items()} for name, result in score.items()}
        result = {
            "rows": int(take.sum()),
            "reference_scores": summarize(key[take], mask[take], outcomes[args.reference]),
            "other_to_reference": {},
        }
        for name, values in outcomes.items():
            if name != args.reference:
                result["other_to_reference"][name] = summarize(
                    key[take], mask[take], values, outcomes[args.reference]
                )
        data["cohorts"][cohort] = result
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps({name: int(out["full_assignment"].sum()) for name, out in score.items()}))
    require(
        all(f["invalid_winners"] == 0 for f in files.values()),
        "Illegal winners scored as failures; see saved report",
    )


if __name__ == "__main__":
    main()
