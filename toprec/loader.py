"""Target names and assignment accuracy of the TT2Q release."""

import numpy as np

TARGET_PATHS = ("had_top/b", "had_top/q1", "had_top/q2", "lep_top/b")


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
