"""Draw CALCE correlation, feature–SOH and out-of-fold prediction figures."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib import pyplot as plt
import numpy as np

from evaluate_calce import (
    CELLS, DEFAULT_DATA, DEFAULT_OUTPUT, FEATURE_FIELDS, TARGET, TRADITIONAL_OUTPUT, load_samples,
)
from plot_calce_soh import COLORS

LABELS = (
    "CC time (s)", "CV time (s)", "CC energy (Wh)", "CC capacity (Ah)",
    "CV capacity (Ah)", "CV energy (Wh)", "CC start voltage (V)",
    "CC voltage rise (V)", "CC mean voltage (V)", "CV capacity share",
)
BLUE = "#26394B"
GRID = "#DEE5EC"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def battery_legend(fig, x, y):
    handles = [
        Line2D([], [], marker="o", color=color, markeredgewidth=0, markersize=5,
               linestyle="none", label=cell)
        for cell, color in zip(CELLS, COLORS, strict=True)
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(x, y), ncols=4,
               frameon=False, borderaxespad=0, columnspacing=1.3, handletextpad=0.4)


def correlation_figure(path):
    labels = (*LABELS, "SOH (%)")
    fields = (*FEATURE_FIELDS, TARGET)
    indices = {field: index for index, field in enumerate(fields)}
    matrix = np.eye(len(fields))
    pooled = [row for row in read_csv(path) if row["battery_id"] == "pooled"]
    for row in pooled:
        i, j = indices[row["feature_x"]], indices[row["feature_y"]]
        matrix[i, j] = float(row["spearman_rho"])
        matrix[j, i] = float(row["pearson_r"])

    fig, ax = plt.subplots(figsize=(7.09, 6.65))
    fig.subplots_adjust(left=0.249, right=0.876, bottom=0.257, top=0.866)
    image = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(fields)), labels, rotation=90, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(fields)), labels)
    ax.tick_params(axis="both", length=0, pad=5, labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, j in np.ndindex(matrix.shape):
        value = matrix[i, j]
        r, g, b, _ = image.cmap(image.norm(value))
        lightness = 0.2126 * r + 0.7152 * g + 0.0722 * b
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7.2,
                color="white" if lightness < 0.53 else "#162A3A")
    bar_ax = fig.add_axes((0.908, 0.41, 0.019, 0.32))
    fig.colorbar(image, cax=bar_ax, ticks=[-1, -0.5, 0, 0.5, 1])
    bar_ax.tick_params(labelsize=8)
    fig.text(0.055, 0.954, "Correlations among charge features and SOH", fontsize=14,
             fontweight="bold", color=BLUE)
    count = int(pooled[0]["n"])
    fig.text(0.055, 0.908,
             f"Pearson below the diagonal  ·  Spearman above  ·  {count:,} cycles pooled",
             fontsize=9, color=BLUE)
    return fig


def feature_figure(data):
    _, cells, x, y = load_samples(data)
    fig, axes = plt.subplots(2, 5, figsize=(11, 5.8), sharey=True)
    fig.subplots_adjust(left=0.074, right=0.986, bottom=0.115, top=0.825, wspace=0.25, hspace=0.39)
    for index, ax in enumerate(axes.flat):
        for cell, color in zip(CELLS, COLORS, strict=True):
            mask = cells == cell
            ax.scatter(x[mask, index], y[mask], s=4.2, color=color,
                       alpha=0.27, linewidths=0, rasterized=True)
        ax.set(xlabel=LABELS[index], ylim=(10, 104), yticks=(20, 40, 60, 80, 100))
        ax.grid(axis="y", color=GRID, linewidth=0.65)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8, length=2.8, labelleft=index % 5 == 0)
    for ax in axes[:, 0]:
        ax.set_ylabel("SOH (%)")
    fig.text(0.075, 0.955, "Charge features versus capacity-based SOH", fontsize=15,
             fontweight="bold", color=BLUE)
    battery_legend(fig, 0.075, 0.915)
    return fig


def prediction_figure(path):
    labels = {
        "ridge": "Ridge", "hist_gradient_boosting": "Histogram gradient boosting",
        "linear_regression": "Linear regression", "random_forest": "Random forest",
        "xgboost": "XGBoost",
    }
    rows = read_csv(path)
    present = {row["model"] for row in rows}
    models = {name: label for name, label in labels.items() if name in present}
    if len(models) not in (2, 3):
        raise ValueError("Expected predictions for the initial or traditional model suite.")
    values = {model: {cell: [] for cell in CELLS} for model in models}
    for row in rows:
        if row["model"] in values:
            values[row["model"]][row["test_battery"]].append(
                (float(row["soh_true_pct"]), float(row["soh_pred_pct"]))
            )
    coordinates = np.array([item for groups in values.values() for points in groups.values() for item in points])
    lower = 10 * np.floor((coordinates.min() - 2) / 10)
    upper = 10 * np.ceil((coordinates.max() + 2) / 10)
    width = 10.25 if len(models) == 3 else 7.09
    left = 0.08 if len(models) == 3 else 0.113
    fig, axes = plt.subplots(1, len(models), figsize=(width, 4.62), sharex=True, sharey=True)
    fig.subplots_adjust(left=left, right=0.96, bottom=0.12, top=0.77, wspace=0.22)
    for ax, (model, label) in zip(axes, models.items(), strict=True):
        ax.plot([lower, upper], [lower, upper], linestyle="--", color="#708399", linewidth=0.8)
        for cell, color in zip(CELLS, COLORS, strict=True):
            observed, predicted = np.array(values[model][cell]).T
            ax.scatter(observed, predicted, s=5, color=color, alpha=0.28, linewidths=0, rasterized=True)
        ax.set(title=label, xlabel="Measured SOH (%)", xlim=(lower, upper), ylim=(lower, upper))
        ax.set_aspect("equal", adjustable="box")
        ax.grid(color=GRID, linewidth=0.65)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Predicted SOH (%)")
    fig.text(left, 0.944, "SOH predictions on unseen batteries", fontsize=14,
             fontweight="bold", color=BLUE)
    battery_legend(fig, left, 0.894)
    return fig


def export(fig, stem, check_panel_alignment):
    if check_panel_alignment:
        from audit_panel_alignment import require_matplotlib_panel_alignment

        require_matplotlib_panel_alignment(
            fig, json_out=stem.with_suffix(".alignment.json"), tolerance_pt=1.5,
            gutter_tolerance_pt=1.5, strict=True,
        )
    fig.savefig(stem.with_suffix(".pdf"), dpi=300)
    fig.savefig(stem.with_suffix(".svg"), dpi=300)
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("diagnostics", "baseline"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--suite", choices=("initial", "traditional"), default="initial")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audit-alignment", action="store_true",
                        help="Requires Nature Figure's panel auditor on PYTHONPATH.")
    args = parser.parse_args()
    if args.output is None:
        args.output = TRADITIONAL_OUTPUT if args.suite == "traditional" else DEFAULT_OUTPUT
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 9,
        "pdf.fonttype": 42, "svg.fonttype": "none", "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.75,
        "axes.labelcolor": BLUE, "xtick.color": BLUE, "ytick.color": BLUE,
    })
    if args.stage == "diagnostics":
        export(correlation_figure(args.output / "correlations.csv"),
               args.output / "correlation_heatmap", False)
        export(feature_figure(args.data), args.output / "feature_scatter", args.audit_alignment)
    else:
        export(prediction_figure(args.output / "predictions.csv"),
               args.output / "prediction_scatter", args.audit_alignment)


if __name__ == "__main__":
    main()
