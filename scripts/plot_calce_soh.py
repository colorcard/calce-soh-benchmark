"""Plot all validated SOH labels and mark local deviations."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/processed/calce"
COLORS = ("#006B9C", "#B45000", "#278069", "#84387D")


def plot(cycles_csv, output):
    series = defaultdict(list)
    with cycles_csv.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            series[row["battery_id"]].append(row)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 9,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.labelcolor": "#243447",
        "xtick.color": "#425267",
        "ytick.color": "#425267",
    })
    fig, ax = plt.subplots(figsize=(7.09, 4.65))
    fig.subplots_adjust(left=0.12, right=0.96, top=0.82, bottom=0.18)
    ax.set_title("Capacity-based SOH declines across all four cells", loc="left",
                 fontsize=13, fontweight="bold", pad=32, color="#172A3A")
    for (battery, rows), color in zip(sorted(series.items()), COLORS, strict=True):
        x = [int(row["battery_cycle"]) for row in rows]
        y = [float(row["soh_pct"]) if row["soh_pct"] else float("nan") for row in rows]
        n = sum(bool(row["soh_pct"]) for row in rows)
        ax.plot(x, y, color=color, linewidth=1, marker=".", markersize=1.15,
                label=f"{battery} ({n:,})")
        flagged = [
            (i, value) for i, value, row in zip(x, y, rows)
            if row["local_soh_outlier"] == "True"
        ]
        if flagged:
            flagged_x, flagged_y = zip(*flagged)
            ax.scatter(flagged_x, flagged_y, s=15, facecolors="none",
                       edgecolors=color, linewidths=0.9, zorder=4)
    ax.set(xlabel="Cycle number within cell", ylabel="SOH (%)", ylim=(0, 105))
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="y", color="#E2E8EF", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncols=4,
              borderaxespad=0, frameon=False, fontsize=8, columnspacing=1.45)
    fig.text(0.12, 0.040,
             "Legend counts give validated labels. Open circles mark local deviations ≥5 percentage points.",
             fontsize=8, color="#425267")

    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "soh_degradation.pdf")
    fig.savefig(output / "soh_degradation.svg")
    fig.savefig(output / "soh_degradation.png", dpi=600)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=Path, default=DEFAULT_DATA / "cycles.csv")
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    plot(args.cycles, args.output)


if __name__ == "__main__":
    main()
