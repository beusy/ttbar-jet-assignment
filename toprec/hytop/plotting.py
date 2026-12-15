"""Plots for training curves, classification performance and physics checks.

Colours follow a colour-vision-deficiency-validated categorical order (fixed,
never cycled); magnitudes (confusion matrix) use a single-hue blue ramp.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: works on clusters / without a display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from sklearn.metrics import auc as sk_auc  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, NEUTRAL = "#e1e0d9", "#c3c2b7", "#898781"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.labelsize": 10, "axes.titleweight": "semibold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "text.color": INK, "legend.frameon": False, "legend.fontsize": 9,
        "lines.linewidth": 2.0, "lines.solid_capstyle": "round",
        "font.family": "sans-serif", "savefig.dpi": 150, "savefig.bbox": "tight",
        "axes.prop_cycle": plt.cycler(color=SERIES),
    })


def _color(i: int) -> str:
    # Past eight classes, fold into a neutral instead of inventing hues.
    return SERIES[i] if i < len(SERIES) else NEUTRAL


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------- training curves
def plot_training_curves(history: list[dict], path: Path) -> None:
    if not history:
        return
    _style()
    ep = [h["epoch"] for h in history]
    panels = [
        ("Loss", [("train", "train_loss"), ("val", "val_loss")], False),
        ("Accuracy", [("train", "train_accuracy"), ("val", "val_accuracy")], False),
        ("Macro F1 (val)", [("val", "val_f1_macro")], False),
        ("Macro ROC AUC (val)", [("val", "val_auc_macro")], False),
        ("Event accuracy (val)", [("val", "val_event_accuracy")], False),
        ("Assignment head (top-1 candidate)", [("train", "train_triplet_accuracy"), ("val", "val_triplet_accuracy")], False),
        ("Learning rate", [("lr", "lr")], True),
    ]
    panels = [p for p in panels if any(k in history[0] for _, k in p[1])]
    ncol = 3
    nrow = -(-len(panels) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.4 * nrow), squeeze=False)
    best_ep = None
    if "val_loss" in history[0]:
        best_ep = ep[int(np.nanargmin([h["val_loss"] for h in history]))]
    for ax, (title, series, logy) in zip(axes.flat, panels):
        for label, key in series:
            if key not in history[0]:
                continue
            color = SERIES[1] if label == "val" else SERIES[0]
            ax.plot(ep, [h.get(key, np.nan) for h in history], color=color, label=label,
                    marker="o" if len(ep) < 30 else None, markersize=4)
        if best_ep is not None and title != "Learning rate":
            ax.axvline(best_ep, color=MUTED, lw=1, ls="--")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if logy:
            ax.set_yscale("log")
        if len(series) > 1:
            ax.legend()
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    if best_ep is not None:
        fig.suptitle(f"dashed line: lowest val loss (epoch {best_ep})", color=INK2, fontsize=9, y=1.0)
    fig.tight_layout()
    _save(fig, path)


# ----------------------------------------------------------------------------- classification
def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], path: Path) -> None:
    _style()
    cm = np.asarray(cm, dtype=np.float64)
    norm = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    C = len(class_names)
    size = max(4.0, 0.9 * C + 2)
    fig, axes = plt.subplots(1, 2, figsize=(2 * size + 1, size))
    for ax, mat, title, fmt in ((axes[0], cm, "Counts", lambda v: f"{int(v):,}"),
                                (axes[1], norm, "Normalised by true class (recall)", lambda v: f"{v:.3f}")):
        rel = mat / mat.max() if mat.max() > 0 else mat
        ax.imshow(rel, cmap=BLUES, vmin=0, vmax=1)
        ax.grid(False)
        ax.set_xticks(range(C), class_names, rotation=35, ha="right")
        ax.set_yticks(range(C), class_names)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(title)
        for i in range(C):
            for j in range(C):
                ax.text(j, i, fmt(mat[i, j]), ha="center", va="center", fontsize=8,
                        color="#ffffff" if rel[i, j] > 0.55 else INK)
    fig.tight_layout()
    _save(fig, path)


def _thin(x: np.ndarray, y: np.ndarray, n: int = 2000):
    if len(x) <= n:
        return x, y
    idx = np.unique(np.linspace(0, len(x) - 1, n).astype(int))
    return x[idx], y[idx]


def plot_roc(y: np.ndarray, probs: np.ndarray, class_names: list[str], path: Path) -> None:
    _style()
    classes = [1] if len(class_names) == 2 else range(len(class_names))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    for c in classes:
        pos = y == c
        if not pos.any() or pos.all():
            continue
        fpr, tpr, _ = roc_curve(pos, probs[:, c])
        auc = sk_auc(fpr, tpr)
        f, t = _thin(fpr, tpr)
        a1.plot(f, t, color=_color(c), label=f"{class_names[c]}  (AUC {auc:.4f})")
        keep = f > 0
        a2.plot(t[keep], 1.0 / f[keep], color=_color(c), label=class_names[c])
    a1.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    a1.set(xlabel="false positive rate", ylabel="true positive rate", title="ROC (one-vs-rest)",
           xlim=(0, 1), ylim=(0, 1.01))
    a1.legend(loc="lower right")
    a2.set_yscale("log")
    a2.set(xlabel="signal efficiency (TPR)", ylabel="background rejection (1 / FPR)",
           title="Background rejection", xlim=(0, 1))
    a2.legend(loc="upper right")
    fig.tight_layout()
    _save(fig, path)


def plot_pr(y: np.ndarray, probs: np.ndarray, class_names: list[str], path: Path) -> None:
    _style()
    classes = [1] if len(class_names) == 2 else range(len(class_names))
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    for c in classes:
        pos = y == c
        if not pos.any() or pos.all():
            continue
        prec, rec, _ = precision_recall_curve(pos, probs[:, c])
        ap = -np.sum(np.diff(rec) * prec[:-1])
        r, p = _thin(rec, prec)
        ax.plot(r, p, color=_color(c), label=f"{class_names[c]}  (AP {ap:.4f})")
        ax.axhline(pos.mean(), color=_color(c), lw=1, ls=":")
    ax.set(xlabel="recall", ylabel="precision", title="Precision-recall (dotted: class prevalence)",
           xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(loc="lower left")
    fig.tight_layout()
    _save(fig, path)


def plot_score_distributions(y: np.ndarray, probs: np.ndarray, class_names: list[str], path: Path) -> None:
    _style()
    classes = [1] if len(class_names) == 2 else list(range(len(class_names)))
    ncol = min(len(classes), 3)
    nrow = -(-len(classes) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.4 * nrow), squeeze=False)
    bins = np.linspace(0, 1, 51)
    for ax, c in zip(axes.flat, classes):
        pos = y == c
        ax.hist(probs[~pos, c], bins=bins, density=True, histtype="step", lw=2, color=NEUTRAL,
                label=f"not {class_names[c]}")
        ax.hist(probs[pos, c], bins=bins, density=True, histtype="step", lw=2, color=_color(c),
                label=class_names[c])
        ax.set_yscale("log")
        ax.set(xlabel=f"p({class_names[c]})", ylabel="density", title=f"Score: {class_names[c]}")
        ax.legend(loc="upper center")
    for ax in axes.flat[len(classes):]:
        ax.axis("off")
    fig.tight_layout()
    _save(fig, path)


def plot_calibration(y: np.ndarray, probs: np.ndarray, path: Path, n_bins: int = 15) -> float:
    """Reliability diagram of the top-label confidence; returns the expected calibration error."""
    _style()
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(np.float64)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)
    cnt = np.bincount(idx, minlength=n_bins)
    acc = np.bincount(idx, weights=correct, minlength=n_bins) / np.clip(cnt, 1, None)
    avg = np.bincount(idx, weights=conf, minlength=n_bins) / np.clip(cnt, 1, None)
    ece = float(np.sum(cnt / max(cnt.sum(), 1) * np.abs(acc - avg)))
    nz = cnt >= 10  # a handful of samples gives a meaningless accuracy point

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.6, 6.2), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    a1.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="perfect calibration")
    a1.plot(avg[nz], acc[nz], color=SERIES[0], marker="o", markersize=5, label="model")
    a1.set(ylabel="accuracy", title=f"Reliability (ECE = {ece:.4f})", ylim=(0, 1.01))
    a1.legend(loc="upper left")
    centers = 0.5 * (edges[1:] + edges[:-1])
    a2.bar(centers, cnt, width=(edges[1] - edges[0]) * 0.9, color=SERIES[0])
    a2.set(xlabel="confidence (max probability)", ylabel="count", xlim=(0, 1))
    a2.set_yscale("log")
    fig.tight_layout()
    _save(fig, path)
    return ece


def plot_per_class_metrics(per_class: dict, path: Path) -> None:
    _style()
    names = list(per_class)
    x = np.arange(len(names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(max(5.5, 1.4 * len(names) + 2), 4.2))
    for k, metric in enumerate(("precision", "recall", "f1")):
        vals = [per_class[n][metric] for n in names]
        ax.bar(x + (k - 1) * w, vals, width=w - 0.02, color=SERIES[k], label=metric)
    ax.set_xticks(x, names)
    ax.set(ylim=(0, 1.05), ylabel="score", title="Per-class precision / recall / F1")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    _save(fig, path)


def plot_classification_report(y: np.ndarray, probs: np.ndarray, metrics: dict,
                               class_names: list[str], out_dir: Path, n_bins: int = 15) -> float:
    valid = y >= 0
    y, probs = y[valid], probs[valid]
    out_dir = Path(out_dir)
    plot_confusion_matrix(np.asarray(metrics["confusion_matrix"]), class_names, out_dir / "confusion_matrix.png")
    plot_roc(y, probs, class_names, out_dir / "roc_curves.png")
    plot_pr(y, probs, class_names, out_dir / "pr_curves.png")
    plot_score_distributions(y, probs, class_names, out_dir / "score_distributions.png")
    plot_per_class_metrics(metrics["per_class"], out_dir / "per_class_metrics.png")
    return plot_calibration(y, probs, out_dir / "calibration.png", n_bins)


# ----------------------------------------------------------------------------- physics
def plot_masses(arrays: dict, path: Path, unit: str = "GeV") -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, key, rng, label in ((axes[0], "top", (0, 400), "m(bqq)"), (axes[1], "w", (0, 250), "m(qq)")):
        bins = np.linspace(*rng, 81)
        pred, true = arrays[f"m_{key}_pred"], arrays[f"m_{key}_true"]
        ok = arrays["top_correct"]
        ax.hist(true[np.isfinite(true)], bins=bins, histtype="step", lw=2, color=NEUTRAL,
                label="truth assignment", density=True)
        ax.hist(pred[np.isfinite(pred)], bins=bins, histtype="step", lw=2, color=SERIES[0],
                label="predicted (all events)", density=True)
        ax.hist(pred[ok & np.isfinite(pred)], bins=bins, histtype="step", lw=2, color=SERIES[1],
                label="predicted (correct triplet)", density=True)
        ref = 172.5 if key == "top" else 80.4
        ax.axvline(ref, color=MUTED, lw=1, ls="--")
        ax.set(xlabel=f"{label} [{unit}]", ylabel="normalised entries",
               title="Hadronic top mass" if key == "top" else "Hadronic W mass")
        ax.legend(loc="upper right")
    fig.tight_layout()
    _save(fig, path)


def plot_triplet_confidence(trip: dict, path: Path, with_b_lep: bool = False) -> None:
    """Triplet head: how sure it is (top candidate's probability) and what a cut on that buys.

    Left: probability of the chosen candidate, split by whether it is the true one
    (hadronic top; with_b_lep: the full b, q, q', b_lep assignment).
    Right: purity (fraction correct) vs fraction of events kept for a cut p >= threshold.
    """
    v = trip["valid"]
    p, ok = trip["prob"][v].astype(np.float64), trip["correct"][v]
    if not len(p):
        return
    _style()
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 4.4))
    bins = np.linspace(0, 1, 51)
    a0.hist(p[ok], bins=bins, histtype="step", lw=2, color=SERIES[0], label=f"correct ({ok.mean():.1%})")
    a0.hist(p[~ok], bins=bins, histtype="step", lw=2, color=SERIES[1], label=f"wrong ({(~ok).mean():.1%})")
    a0.set_yscale("log")
    what = "assignment" if with_b_lep else "triplet"
    a0.set(xlabel=f"probability of the chosen {what}", ylabel="events",
           title="Quadruplet-head confidence" if with_b_lep else "Triplet-head confidence")
    a0.legend(loc="upper left")

    order = np.argsort(-p, kind="stable")
    kept = np.arange(1, len(p) + 1) / len(p)
    purity = np.cumsum(ok[order]) / np.arange(1, len(p) + 1)
    a1.plot(*_thin(kept, purity), color=SERIES[0])
    for thr in (0.5, 0.8, 0.9, 0.95):
        n = int((p >= thr).sum())
        if 0 < n < len(p):
            a1.plot(kept[n - 1], purity[n - 1], "o", color=SERIES[1], markersize=5)
            a1.annotate(f"p ≥ {thr}", (kept[n - 1], purity[n - 1]), textcoords="offset points",
                        xytext=(6, 4), fontsize=8, color=INK2)
    a1.axhline(ok.mean(), color=MUTED, lw=1, ls="--")
    a1.set(xlabel="fraction of events kept (cut on probability)", ylabel="fraction fully correct (4 jets)" if with_b_lep else "fraction with correct hadronic top",
           title="Purity vs efficiency", xlim=(0, 1.01))
    fig.tight_layout()
    _save(fig, path)
