"""Classification metrics (sklearn-based) computed on collected predictions."""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
    log_loss, precision_recall_fscore_support, roc_auc_score,
)


def classification_metrics(y: np.ndarray, probs: np.ndarray, class_names: list[str]) -> dict:
    valid = y >= 0
    y, probs = y[valid], probs[valid]
    C = len(class_names)
    labels = np.arange(C)
    pred = probs.argmax(1)
    out: dict = {"n_samples": int(len(y))}
    if len(y) == 0:
        return out

    out["accuracy"] = float(accuracy_score(y, pred))
    out["balanced_accuracy"] = float(balanced_accuracy_score(y, pred))
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y, pred, labels=labels, average=avg, zero_division=0)
        out[f"precision_{avg}"], out[f"recall_{avg}"], out[f"f1_{avg}"] = float(p), float(r), float(f)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    out["per_class"] = {
        name: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
        for i, name in enumerate(class_names)
    }
    out["confusion_matrix"] = confusion_matrix(y, pred, labels=labels).tolist()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p64 = probs.astype(np.float64)
        p64 /= p64.sum(1, keepdims=True)  # float32 softmax may not sum to exactly 1
        out["log_loss"] = float(log_loss(y, p64, labels=labels))

    aucs, aps = {}, {}
    for i, name in enumerate(class_names):
        pos = y == i
        if pos.any() and (~pos).any():
            aucs[name] = float(roc_auc_score(pos, probs[:, i]))
            aps[name] = float(average_precision_score(pos, probs[:, i]))
    out["roc_auc_per_class"] = aucs
    out["average_precision_per_class"] = aps
    if C == 2:  # binary: the AUC of the positive class
        out["auc_macro"] = aucs.get(class_names[1], float("nan"))
    else:
        out["auc_macro"] = float(np.mean(list(aucs.values()))) if aucs else float("nan")
    out["ap_macro"] = float(np.mean(list(aps.values()))) if aps else float("nan")
    return out


def event_accuracy(y: np.ndarray, pred: np.ndarray, group: np.ndarray) -> float:
    """Fraction of events in which every prediction (node / pair) is correct."""
    valid = y >= 0
    wrong = np.zeros(group.max() + 1 if len(group) else 0, dtype=bool)
    np.logical_or.at(wrong, group[valid], pred[valid] != y[valid])
    present = np.zeros_like(wrong)
    present[group[valid]] = True
    return float((~wrong[present]).mean()) if present.any() else float("nan")


def summary_line(m: dict) -> str:
    keys = [("loss", "loss"), ("acc", "accuracy"), ("bal_acc", "balanced_accuracy"),
            ("f1", "f1_macro"), ("auc", "auc_macro"), ("evt_acc", "event_accuracy"),
            ("top_acc", "triplet_accuracy"), ("top_acc_base", "triplet_accuracy_base"),
            ("topk_recall", "rerank_recall")]
    return " ".join(f"{k}={m[v]:.4f}" for k, v in keys if v in m)
