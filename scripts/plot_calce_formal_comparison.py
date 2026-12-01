"""Compare three official CALCE out-of-fold prediction sets on shared axes."""

import argparse
from collections import defaultdict
from math import ceil, floor, isfinite, sqrt
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from encode_calce import DEFAULT_SNAPSHOT, ROOT, load_snapshot
from plot_calce_diagnostics import BLUE, GRID, read_csv
from plot_calce_soh import COLORS

MODELS = (
    ("xgboost", "XGBoost", "data/processed/calce/traditional_baseline/predictions.csv"),
    ("qwen3_all10", "Qwen3 all10", "runs/calce_qwen3_formal_v1/all10/outer_pooled/predictions.csv"),
    ("mlp_all10", "MLP all10", "runs/calce_mlp_v1/predictions.csv"),
)


def load_predictions():
    _, _, manifest = load_snapshot(DEFAULT_SNAPSHOT)
    truth = {row["cycle_id"]: (row["battery_id"], float(row["soh_pct"]))
             for row in read_csv(DEFAULT_SNAPSHOT / "features.csv")}
    if len(truth) != manifest["counts"]["modeling_samples"]:
        raise ValueError("The frozen feature table has a mismatched cycle count.")
    values = {}
    for name, label, filename in MODELS:
        rows = {}
        for row in read_csv(ROOT / filename):
            if row["model"] != name:
                continue
            key = row["cycle_id"]
            observed = float(row["soh_true_pct"])
            predicted = float(row["soh_pred_pct"])
            if (key in rows or (row["test_battery"], observed) != truth.get(key)
                    or not isfinite(predicted) or row.get("valid_json", "True") != "True"):
                raise ValueError(f"Invalid or misaligned prediction for {name}/{key}.")
            rows[key] = (observed, predicted)
        if rows.keys() != truth.keys():
            raise ValueError(f"Missing frozen cycles in {name} predictions.")
        values[label] = rows
    return truth, values


def comparison_figure(truth, values):
    groups = defaultdict(list)
    for key, (battery, _) in truth.items():
        groups[battery].append(key)
    endpoints = [value for rows in values.values() for pair in rows.values() for value in pair]
    lo, hi = 20 * floor((min(endpoints) - 2) / 20), 20 * ceil((max(endpoints) + 2) / 20)
    ticks = list(range(lo, hi + 1, 20))
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 10,
        "pdf.fonttype": 42, "svg.fonttype": "none", "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.75,
        "axes.labelcolor": BLUE, "xtick.color": BLUE, "ytick.color": BLUE,
    })
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 5.05), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.078, right=0.982, bottom=0.123, top=0.679, wspace=0.17)
    colors = dict(zip(sorted(groups), COLORS, strict=True))
    for tag, axis, (label, rows) in zip("abc", axes, values.items(), strict=True):
        axis.plot((lo, hi), (lo, hi), linestyle="--", color="#64788B", linewidth=0.85, zorder=1.5)
        for battery, keys in sorted(groups.items()):
            observed, predicted = zip(*(rows[key] for key in keys), strict=True)
            axis.scatter(observed, predicted, color=colors[battery], s=8,
                         alpha=0.35, linewidths=0, rasterized=True)
        errors = [pred - target for target, pred in rows.values()]
        mae, rmse = mean(abs(error) for error in errors), sqrt(mean(error**2 for error in errors))
        axis.text(0, 1.15, tag, transform=axis.transAxes, fontweight="bold", fontsize=12, color=BLUE)
        axis.text(0.075, 1.15, label, transform=axis.transAxes, fontweight="bold", fontsize=12, color=BLUE)
        axis.text(0, 1.056, f"MAE {mae:.3f}   RMSE {rmse:.3f} pp", transform=axis.transAxes,
                  fontsize=9, color=BLUE)
        axis.set(xlim=(lo, hi), ylim=(lo, hi), xticks=ticks, yticks=ticks, xlabel="Measured SOH (%)")
        axis.set_aspect("equal", adjustable="box")
        axis.grid(color=GRID, linewidth=0.6)
        axis.set_axisbelow(True)
        axis.tick_params(length=3.0, labelsize=9)
    axes[0].set_ylabel("Predicted SOH (%)")
    left = axes[0].get_position().x0
    fig.text(left, 0.927, "SOH predictions on held-out batteries", fontweight="bold", fontsize=19, color=BLUE)
    fig.text(left, 0.878, f"{len(truth):,} cycles per model across four outer test folds", fontsize=10, color=BLUE)
    handles = [Line2D([], [], marker="o", color=color, markersize=5, linewidth=0, label=battery)
               for battery, color in colors.items()]
    handles.append(Line2D([], [], color="#64788B", linestyle="--", label="Perfect agreement"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left, 0.847), ncols=5,
               frameon=False, borderaxespad=0, columnspacing=1.25, handletextpad=0.4)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    parser.add_argument("--audit-alignment", action="store_true",
                        help="Requires the optional panel auditor on PYTHONPATH.")
    args = parser.parse_args()
    fig = comparison_figure(*load_predictions())
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.output / "calce_formal_prediction_scatter"
    if args.audit_alignment:
        from audit_panel_alignment import require_matplotlib_panel_alignment

        require_matplotlib_panel_alignment(fig, json_out=stem.with_suffix(".alignment.json"),
                                           require_panel_labels=True, strict=True)
    fig.savefig(stem.with_suffix(".pdf"), dpi=300)
    fig.savefig(stem.with_suffix(".svg"), dpi=300)
    fig.savefig(stem.with_suffix(".png"), dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    main()
