"""Portable, model-independent reader for the paired TT2Q classroom dataset.

Requires numpy and h5py. Never loads truth metadata as model features.
"""

from pathlib import Path

import h5py
import numpy as np

TARGET_PATHS = ("had_top/b", "had_top/q1", "had_top/q2", "lep_top/b")


def batches(
    directory,
    split="train",
    *,
    jet_features,
    batch_size=1024,
    event_features=(
        "lepton_log1p_pt",
        "lepton_eta",
        "lepton_sin_phi",
        "lepton_cos_phi",
        "lepton_charge",
        "MET_log1p_pt",
        "MET_sin_phi",
        "MET_cos_phi",
    ),
):
    """Yield unstandardized inputs, masks and labels; choose features explicitly.

    Rows are grouped by source file. Training code should shuffle training rows
    or use a shuffle buffer; preserve the provided validation/test membership.
    Fit any standardization on valid training values only, then reset invalid
    entries to zero. Validity masks can also be concatenated to model inputs.
    """
    paths = sorted((Path(directory) / "hdf5").glob(f"{split}-*.h5"))
    if not paths:
        raise FileNotFoundError(f"No HDF5 shards for {split}")
    if not jet_features or not event_features or batch_size < 1:
        raise ValueError("Choose jet/event features and a positive batch size")
    for path in paths:
        with h5py.File(path, "r") as f:
            if not f.attrs["complete"]:
                raise ValueError(f"Incomplete shard: {path}")
            for start in range(0, len(f["INPUTS/Jets/MASK"]), batch_size):
                rows = slice(start, start + batch_size)
                yield {
                    "jets": np.stack([f[f"INPUTS/Jets/{x}"][rows] for x in jet_features], -1),
                    "jet_mask": f["INPUTS/Jets/MASK"][rows],
                    "jet_feature_valid": np.stack([f[f"VALIDITY/Jets/{x}"][rows] for x in jet_features], -1),
                    "event": np.stack([f[f"INPUTS/Event/{x}"][rows] for x in event_features], -1),
                    "event_feature_valid": np.stack(
                        [f[f"VALIDITY/Event/{x}"][rows] for x in event_features], -1
                    ),
                    "targets": np.stack([f[f"TARGETS/{x}"][rows] for x in TARGET_PATHS], -1),
                }


def assignment_accuracy(predicted, target, jet_mask):
    """Unweighted accuracy; W daughters interchangeable, four jets distinct.

    Column order: hadronic b, W jet 1, W jet 2, leptonic b.
    Outputs with invalid, repeated or padded jet indices count as incorrect.
    """
    predicted, target, jet_mask = map(np.asarray, (predicted, target, jet_mask))
    if predicted.shape != target.shape or predicted.ndim != 2 or predicted.shape[1] != 4:
        raise ValueError("Expected predictions and targets with shape (N, 4)")
    if not np.issubdtype(predicted.dtype, np.integer):
        raise TypeError("Predicted jet indices must be integers")
    if jet_mask.ndim != 2 or len(jet_mask) != len(target) or not len(target):
        raise ValueError("Expected a nonempty, aligned real-jet mask")
    valid = ((predicted >= 0) & (predicted < jet_mask.shape[1])).all(axis=1)
    valid &= (np.diff(np.sort(predicted, axis=1), axis=1) != 0).all(axis=1)
    safe = np.clip(predicted, 0, jet_mask.shape[1] - 1)
    valid &= np.take_along_axis(jet_mask, safe, axis=1).all(axis=1)
    w = (np.sort(predicted[:, 1:3], axis=1) == np.sort(target[:, 1:3], axis=1)).all(axis=1)
    had = w & (predicted[:, 0] == target[:, 0])
    return {
        "full_assignment": float(np.mean(valid & had & (predicted[:, 3] == target[:, 3]))),
        "hadronic_top": float(np.mean(valid & had)),
        "W_pair": float(np.mean(valid & w)),
    }
