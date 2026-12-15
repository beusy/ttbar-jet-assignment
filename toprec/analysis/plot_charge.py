"""Make the figure from charge.json, with no event-level inputs."""

import json
from pathlib import Path
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

here = Path(__file__).resolve().parents[2] / "results/diagnostics"
output = here.parents[1] / "work/figures"
output.mkdir(parents=True, exist_ok=True)
d = json.loads((here / "charge.json").read_text())
mpl.rcParams.update(
    {
        "font.size": 10.3,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "mathtext.fontset": "dejavusans",
        "axes.axisbelow": True,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "legend.fontsize": 9.25,
        "axes.labelpad": 5,
        "legend.frameon": False,
        "axes.edgecolor": "#354451",
        "text.color": "#18232d",
        "axes.labelcolor": "#18232d",
    }
)
ink = "#152839"
blue = "#2369a0"
gold = "#cd7121"
fig, (a, b) = plt.subplots(1, 2, figsize=(8.35, 3.22))
fig.subplots_adjust(bottom=0.2, top=0.865, left=0.080, right=0.988, wspace=0.32)
for ax in (a, b):
    ax.grid(axis="y", color="#dce2e6", linewidth=0.58)
    ax.tick_params(labelsize=9.4)
a.set_title("(a)  Selection efficiency", loc="left", fontweight="bold", pad=8)
b.set_title("(b)  Charge reconstruction", loc="left", fontweight="bold", pad=8)
centers = np.arange(-1.625, 1.126, 0.25)
p, lo, hi = np.array([x["fraction"] for x in d["efficiency"]]).T * 100
a.axhline(100 * d["retained_fraction"][0], ls=(0, (4, 2)), color="#64707a", lw=1)
a.text(1.225, 60.5, "Overall 59.6%", fontsize=9, ha="right", va="bottom", color="#424d58")
a.errorbar(
    centers, p, xerr=0.124, yerr=[p - lo, hi - p], color=blue, elinewidth=1.1, fmt="o", ms=4.5, zorder=3
)
a.set(
    ylim=(40, 66),
    xlim=(-1.75, 1.25),
    xlabel=r"Truth-matched signed charge $C_{\mathrm{match}}$",
    ylabel="Events retained (%)",
    xticks=np.arange(-1.5, 1.1, 0.5),
    yticks=[40, 45, 50, 55, 60, 65],
)
a.xaxis.set_minor_locator(MultipleLocator(0.25))
cats = ["four", "five", "six_plus", "all"]
x = np.arange(4, dtype=float)
x[-1] += 0.22
b.axvline(2.61, color="#b9c5cc", lw=0.8)
for off, key, c, label in (
    (-0.18, "hard", gold, "Best assignment"),
    (0.18, "weighted", blue, "Probability weighted"),
):
    y, l, h = np.array([d["errors"][g][key] for g in cats]).T
    b.bar(x + off, y, width=0.327, color=c, label=label, zorder=2)
    b.errorbar(
        x + off,
        y,
        yerr=[y - l, h - y],
        color=ink,
        elinewidth=1.0,
        capsize=2.1,
        capthick=1.0,
        fmt="none",
        zorder=3,
    )
b.set(
    xlim=(-0.54, 3.76),
    ylim=(0, 0.405),
    yticks=[0, 0.1, 0.2, 0.3, 0.4],
    ylabel="RMS error in signed charge",
    xlabel="Number of jets",
)
b.set_xticks(x, ["4", "5", r"$\geq 6$", "All"])
b.legend(loc="upper left", handlelength=1.05, handletextpad=0.5, borderaxespad=0.15)
fig.savefig(output / "charge-validation.pdf", metadata={"Title": "W-pair charge on 60,000 validation events"})
