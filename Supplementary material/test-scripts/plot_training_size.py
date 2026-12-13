"""Draw the IEEE single-column figure from the measured, per-pair means."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "output" / "training-size" / "summary.csv"
OUTPUT = ROOT / "output" / "training-size"
STYLES = {
    "Random forest": ("RF", "#00618B", "o", "-"),
    "SVM": ("SVM", "#B04310", "s", (0, (5, 2))),
    "k-nearest neighbours": ("k-NN", "#20755D", "^", (0, (2, 1.6))),
}


def draw():
    """Draw mean precision and the unfiltered baseline for Figure 5."""
    with DATA.open(encoding="utf-8", newline="") as f:
        data = list(csv.DictReader(f))
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.labelsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#80909B", "axes.linewidth": 0.55})
    fig, ax = plt.subplots(figsize=(3.49, 2.03))
    fig.subplots_adjust(left=.16, right=.975, bottom=.205, top=.84)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE5EA", lw=.5)
    ax.tick_params(labelsize=7.5, length=2.2, width=.55, color="#80909B", pad=2.5)
    for name, (label, color, marker, dash) in STYLES.items():
        points = sorted((int(r["n"]), 100*float(r["success_rate"]))
                        for r in data if r["model"] == name)
        x, y = zip(*points)
        ax.plot(x, y, label=label, color=color, marker=marker, linestyle=dash,
                linewidth=1.3, markersize=4.1, markeredgecolor="white", markeredgewidth=.45)
    base = 100*float(data[0]["unfiltered_success"])
    ax.axhline(base, color="#56636E", linewidth=.95, linestyle=(0, (4, 2)))
    ax.text(120, base+1.05, f"All sampled grasps ({base:.1f}%)", ha="center", va="bottom",
            fontsize=7.25, color="#455461")
    ax.set(xlim=(33,207), ylim=(48.8,75), xticks=x,
           xlabel="Training grasps per gripper–object pair",
           ylabel="Grasp success rate (%)")
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.legend(loc="lower center", bbox_to_anchor=(.5,1.015), ncol=3, frameon=False,
              fontsize=8, handlelength=2.2, borderaxespad=0, handletextpad=.5, columnspacing=1.5)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    fig.savefig(OUTPUT / "success-vs-size.pdf", metadata={"Title": "Grasp success vs training set size"})
    fig.savefig(OUTPUT / "success-vs-size.png", dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    draw()
