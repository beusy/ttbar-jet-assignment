"""Render the report figure using the aggregate bin table only."""

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt

here = Path(__file__).resolve().parents[2] / "results/diagnostics"
output = here.parents[1] / "work/figures"
output.mkdir(parents=True, exist_ok=True)
b = np.genfromtxt(here / "calibration-bins.csv", delimiter=",", names=True)
x, y, n = b["mean_confidence"], b["accuracy"], b["events"]
assert len(n) == 15 and n.sum() == 100000 and n[0] == 2
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 9.4,
        "axes.labelsize": 9.6,
        "axes.labelpad": 4,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "axes.titlesize": 10,
        "axes.titlepad": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.72,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.axisbelow": True,
        "text.color": "#162430",
        "axes.labelcolor": "#162430",
        "axes.edgecolor": "#44515b",
        "xtick.color": "#233241",
        "ytick.color": "#233241",
    }
)
blue, ink, gray = "#216197", "#103d63", "#54636e"
fig, (ax, hist) = plt.subplots(1, 2, figsize=(7.02, 3.12))
fig.subplots_adjust(left=0.088, bottom=0.18, top=0.884, right=0.981, wspace=0.325)
for panel in (ax, hist):
    panel.set_xticks(np.linspace(0, 1, 6))
    panel.xaxis.set_major_formatter(mt.FormatStrFormatter("%.1f"))
    panel.grid(axis="y", lw=0.55, color="#dce2e7")
    panel.tick_params(pad=3.2)
ax.set(
    xlim=(-0.005, 1.02), ylim=(-0.005, 1.02), xlabel=r"Mean $p_{\max}$ in bin", ylabel="Full-event accuracy"
)
ax.set_yticks(np.linspace(0, 1, 6))
ax.yaxis.set_major_formatter(mt.FormatStrFormatter("%.1f"))
ax.set_title("(a)  Assignment reliability", loc="left", fontweight="medium")
ax.plot([0, 1], [0, 1], lw=1.0, dashes=(4, 2.5), color=gray, zorder=1, label="Perfect calibration")
ax.errorbar(
    x[1:],
    y[1:],
    yerr=[y[1:] - b["accuracy_lo"][1:], b["accuracy_hi"][1:] - y[1:]],
    fmt="o",
    color=blue,
    mfc=blue,
    mec="white",
    mew=0.42,
    ms=4.6,
    elinewidth=1.05,
    ecolor=ink,
    capsize=2.1,
    zorder=3,
)
ax.scatter(x[0], y[0], s=20, edgecolor=gray, facecolor="white", zorder=5, lw=1.1)
ax.annotate(
    "1 of 2 correct",
    (x[0], y[0]),
    xytext=(6, 1),
    textcoords="offset points",
    va="center",
    ha="left",
    fontsize=8,
    color=gray,
)
ax.legend(
    loc="upper left", frameon=False, fontsize=8.1, borderaxespad=0.15, handlelength=2.2, handletextpad=0.5
)
hist.set_title("(b)  Events per confidence bin", loc="left", fontweight="medium")
hist.set(
    xlim=(0, 1),
    xlabel=r"Assignment confidence $p_{\max}$",
    ylabel="Test events",
    yscale="log",
    ylim=(1, 130000),
)
hist.set_yticks(10.0 ** np.arange(6), labels=["1", "10", "100", "1,000", "10,000", "100,000"])
hist.yaxis.set_minor_locator(mt.NullLocator())
c = (b["low"] + b["high"]) / 2
hist.bar(c, n - 1, width=0.057, bottom=1, color=blue, lw=0)
hist.text(c[0], 3.0, "2", ha="center", va="bottom", fontsize=8.3, color=ink)
hist.annotate(
    "54,261",
    xy=(c[-1] - 0.028, n[-1]),
    xytext=(-7, 0),
    textcoords="offset points",
    ha="right",
    va="center",
    color=ink,
    fontsize=8.6,
)
fig.savefig(
    output / "calibration-reliability.pdf",
    metadata={"Title": "Assignment reliability of the five-network ensemble on 100,000 test events"},
)
plt.close(fig)
