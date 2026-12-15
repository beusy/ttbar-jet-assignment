"""Freeze by exact checkpoint monitor, and write keyed SPA-Net predictions using its native decoder."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from spanet.evaluation import load_model, evaluate_on_test_dataset

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--converted", required=True, type=Path)
parser.add_argument("--keys", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--gpu", action="store_true")
args = parser.parse_args()
folder = here
best = json.loads((folder / "best.json").read_text())
if best["epoch_count"] != 50:
    raise RuntimeError("Reference fit has not completed all 50 epochs.")
checkpoint = folder / best["checkpoint"]
with args.converted.open("rb") as f, h5py.File(args.keys) as sidecar:
    if hashlib.file_digest(f, "sha256").hexdigest() != sidecar.attrs["converted_sha256"]:
        raise ValueError("Feature-file digest differs from the keyed sidecar digest.")
if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != best["sha256"]:
    raise ValueError("Checkpoint digest mismatch.")
model = load_model(
    str(folder),
    str(args.converted.resolve()),
    str(here / "event.yaml"),
    512,
    args.gpu,
    fp16=False,
    checkpoint=str(checkpoint),
)
evaluation = evaluate_on_test_dataset(model, return_full_output=False, fp16=False)
p = np.column_stack([evaluation.assignments["had_top"], evaluation.assignments["lep_top"]]).astype("i2")
with h5py.File(args.converted) as inp, h5py.File(args.keys) as keys:
    uuid, entry = keys["source_uuid"][:], keys["source_entry"][:]
    mask = inp["INPUTS/Jets/MASK"][:].astype(bool)
    assert p.shape == (len(entry), 4) and mask.shape[0] == len(p) and uuid.shape == (len(p), 4)
    assert (p >= 0).all() and (p < mask.shape[1]).all() and mask[np.arange(len(p))[:, None], p].all()
    assert (np.diff(np.sort(p, axis=1), axis=1) > 0).all()
    with args.output.open("xb") as f:
        np.savez_compressed(
            f,
            pred=p,
            source_uuid=uuid,
            source_entry=entry,
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            had_top_probability=evaluation.assignment_probabilities["had_top"],
            lep_top_probability=evaluation.assignment_probabilities["lep_top"],
        )
