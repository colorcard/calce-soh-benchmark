"""Render CALCE presentation figures from the frozen data and formal results."""

import argparse
from collections import defaultdict
import csv
from itertools import groupby
import json
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np
from openpyxl import load_workbook

from encode_calce import DEFAULT_SNAPSHOT, ROOT, load_snapshot
from plot_calce_diagnostics import BLUE, GRID, read_csv
from prepare_calce import HEADERS

QWEN = ROOT / "runs/calce_qwen3_formal_v1"
MLP = ROOT / "runs/calce_mlp_v1"
AUDIT = ROOT / "runs/calce_cost_anomalies_v1"
BASELINE = ROOT / "data/processed/calce/traditional_baseline"
DEFAULT_OUTPUT = ROOT / "figures/calce_story"
TEAL, ORANGE, STEEL = "#147D74", "#A74816", "#4C6584"
METHODS = (("mlp_all10", "MLP all10", TEAL, "o"),
           ("qwen3_all10", "Qwen3 all10", ORANGE, "s"),
           ("xgboost", "XGBoost", STEEL, "^"))
CASES = ("CS2_36-0926", "CS2_36-0927", "CS2_36-0928")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def header(fig, title, subtitle, left=0.085):
    fig.text(left, 0.942, title, fontsize=21, fontweight="bold", color=BLUE)
    fig.text(left, 0.884, subtitle, fontsize=10.5, color=BLUE)


def panel(ax, tag, title):
    ax.set_title(f"{tag}   {title}", loc="left", fontweight="bold", pad=10)
    ax.tick_params(length=3)
    ax.set_axisbelow(True)


def note(fig, text, left=0.085):
    fig.text(left, 0.038, text, fontsize=9, color=BLUE)


def legend(fig, entries, x=0.085, y=0.833):
    handles = [Line2D([], [], marker=mark, color=color, markersize=5.5, linewidth=0, label=name)
               for name, color, mark in entries]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(x, y), ncols=len(handles),
               frameon=False, borderaxespad=0, columnspacing=1.5, handletextpad=0.4)


def workflow(manifest, protocol):
    counts = manifest["counts"]
    fold = protocol["folds"][0]
    fig = plt.figure(figsize=(11.8, 5.9))
    header(fig, "From workbook audit to independent testing",
           "CALCE CS2_35–CS2_38  |  one full battery is held out in each outer fold", left=0.07)

    def card(x, y, w, h, title, body, color):
        fig.add_artist(FancyBboxPatch((x, y), w, h, transform=fig.transFigure,
                                     boxstyle="round,pad=0.006", linewidth=0, facecolor=color))
        fig.text(x + 0.018, y + h - 0.042, title, fontsize=12, color=BLUE, fontweight="bold")
        fig.text(x + 0.018, y + h - 0.083, body, fontsize=10.5, va="top", linespacing=1.5, color=BLUE)

    specs = (
        ("Deduplicate files", f"{counts['original_workbooks']} original workbooks\n{counts['unique_workbooks']} unique workbooks"),
        ("Check each cycle", f"{counts['deduplicated_cycles']:,} deduplicated cycles\n{counts['valid_soh_labels']:,} valid SOH labels"),
        ("Freeze model inputs", f"{counts['modeling_samples']:,} modeling cycles\ncore3 and all10 features"),
        ("Test held-out battery", "Three batteries for refit\nOne battery for testing"),
    )
    for i, (title, text) in enumerate(specs):
        x = 0.07 + i * 0.221
        card(x, 0.625, 0.197, 0.158, title, text, "#DCEFEA" if i == 3 else "#E9EFF4")
        if i < len(specs) - 1:
            fig.text(x + 0.207, 0.702, "›", fontsize=15, color=STEEL, ha="center", va="center")

    fig.text(0.07, 0.539, f"Example outer fold  |  {fold['test']} held out", fontsize=15, fontweight="bold", color=BLUE)
    headings = ((0.07, "Inner split"), (0.25, "Fit"), (0.55, "Validate"))
    for x, title in headings:
        fig.text(x, 0.467, title, fontsize=11, fontweight="bold", color=BLUE)
    for i, inner in enumerate(fold["inner_folds"]):
        y = 0.407 - i * 0.058
        for (x, _), field in zip(headings, (str(i+1), " + ".join(inner["train"]), inner["validation"]), strict=True):
            fig.text(x, y, field, color=BLUE, fontsize=11)
    card(0.724, 0.278, 0.206, 0.209, "Select and refit", "Mean inner validation MAE\nRefit on the 3 training cells\nScore CS2_35 once", "#DCEFEA")
    note(fig, "Repeat with CS2_36, CS2_37 and CS2_38 as the outer test battery.", left=0.07)
    return fig


def tuning():
    rows = read_csv(QWEN / "inner_results.csv")
    values = defaultdict(dict)
    for r in rows:
        key = r["features"], r["method"], int(r["epoch"]), r["outer_test"]
        assert r["outer_test"] != r["validation"] and r["validation"] not in values[key]
        values[key][r["validation"]] = float(r["mae_pp"])
    assert len(values) == 48 and all(len(group) == 3 for group in values.values())
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.8), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.96, bottom=0.18, top=0.727, wspace=0.15)
    header(fig, "Fine-tuning on the inner validation batteries", "Mean MAE across outer-fold development sets, with the range across the four sets")
    methods = (("lora", "BF16 LoRA", STEEL, "o"), ("qlora", "4-bit QLoRA", ORANGE, "s"))
    legend(fig, [(label, color, marker) for _, label, color, marker in methods])
    epochs = np.array([1, 3, 5])
    for tag, ax, feature in zip("ab", axes, ("core3", "all10"), strict=True):
        panel(ax, tag, feature)
        for offset, (method, _, color, marker) in zip((-0.12, 0.12), methods, strict=True):
            per_epoch = [[mean(group.values()) for (f, m, e, _), group in values.items()
                          if (f, m, e) == (feature, method, epoch)] for epoch in epochs]
            avg = np.array([mean(group) for group in per_epoch])
            low, high = np.min(per_epoch, axis=1), np.max(per_epoch, axis=1)
            ax.errorbar(epochs+offset, avg, yerr=(avg-low, high-avg), color=color, marker=marker,
                        linewidth=1.5, elinewidth=1.15, capsize=4, markersize=6)
        ax.set(xlim=(0.6, 5.4), xticks=epochs, xlabel="Epoch", ylim=(0.85, 2.0))
        ax.grid(axis="y", color=GRID)
    axes[0].set_ylabel("Validation MAE (SOH pp)")
    note(fig, "Each outer-fold value averages its three validation batteries. Final settings were selected separately inside each fold.")
    return fig


def comparisons():
    scores = {}
    for parent in (MLP, BASELINE, QWEN / "core3/outer_pooled", QWEN / "all10/outer_pooled"):
        for row in read_csv(parent / "metrics.csv"):
            key = row["model"], row["scope"], row["soh_group"]
            scores[key] = row
    return scores


def model_comparison(scores):
    entries = (("mlp_all10", "MLP all10", TEAL), ("mlp_core3", "MLP core3", TEAL),
               ("xgboost", "XGBoost", STEEL), ("qwen3_all10", "Qwen3 all10", ORANGE),
               ("qwen3_core3", "Qwen3 core3", ORANGE), ("random_forest", "Random Forest", STEEL),
               ("linear_regression", "Linear Regression", STEEL))
    entries = sorted(entries, key=lambda item: float(scores[item[0], "pooled", "all"]["mae_pp"]))
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.8), sharey=True)
    fig.subplots_adjust(left=0.18, right=0.96, bottom=0.18, top=0.718, wspace=0.19)
    header(fig, "Overall error and variation across held-out batteries",
           "Seven model configurations evaluated on the same 3,794 cycles", left=0.07)
    handles = (Line2D([], [], marker="D", color=BLUE, linewidth=0, label="Pooled over all cycles"),
               Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor="#8998A7",
                      linewidth=0, label="Individual battery"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.07, 0.833), ncols=2,
               frameon=False, borderaxespad=0, columnspacing=1.5, handletextpad=0.4)
    batteries = tuple(read_json(DEFAULT_SNAPSHOT / "manifest.json")["counts"]["modeling_samples_by_battery"])
    for tag, ax, metric, title in zip("ab", axes, ("mae_pp", "rmse_pp"), ("MAE", "RMSE"), strict=True):
        panel(ax, tag, title)
        for y, (model, _, color) in enumerate(entries):
            pooled = scores[model, "pooled", "all"]
            cell_rows = [scores[model, battery, "all"] for battery in batteries]
            assert sum(int(row["n"]) for row in cell_rows) == int(pooled["n"])
            points = [float(row[metric]) for row in cell_rows]
            ax.hlines(y, min(points), max(points), color="#B7C4D0", linewidth=1.3, zorder=1)
            ax.scatter(points, [y]*len(points), s=28, facecolors="white", edgecolors="#8998A7", zorder=2)
            ax.scatter(float(pooled[metric]), y, s=47, marker="D", color=color, zorder=3)
        ax.set(xlim=(0, 1.85 if metric == "mae_pp" else 5.3), ylim=(6.55, -0.55), xlabel="SOH error (pp)")
        ax.grid(axis="x", color=GRID)
    axes[0].set_yticks(range(len(entries)), [label for _, label, _ in entries])
    note(fig, "Rows are ordered by pooled MAE. Each horizontal segment spans the minimum and maximum battery-level error.", left=0.07)
    return fig


def cost(scores):
    blocks = read_json(AUDIT / "latency.json")["folds"]
    entries = []
    for feature in ("all10", "core3"):
        folds = [row for row in blocks if row["feature_set"] == feature]
        assert len(folds) == 4
        for family, short, color in (("mlp", "MLP", TEAL), ("qwen", "Qwen3", ORANGE)):
            recorded = [item["ms"] for row in folds for item in row[f"{family}_inference"]]
            assert len(recorded) == 384
            seconds = sum(row[f"{family}_refit_seconds"] for row in folds)
            if family == "mlp":
                low, high = sorted(row["mlp_parameters"] for row in folds)[::3]
                label = f"{low}–{high}" if low != high else str(low)
                model = "mlp"
            else:
                label = "17.43M"
                model = "qwen3"
            mae = float(scores[f"{model}_{feature}", "pooled", "all"]["mae_pp"])
            entries.append((f"{short} {feature}\n{label} trainable", color, mae, seconds, median(recorded)))
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 5.8), sharey=True)
    fig.subplots_adjust(left=0.176, right=0.97, bottom=0.205, top=0.755, wspace=0.33)
    header(fig, "Accuracy and compute cost", "Same held-out cycles; CPU MLP and GPU Qwen3 on the same workstation", left=0.07)
    titles = ("Overall MAE", "Four refits", "Batch-1 latency P50")
    limits = ((0, 1.22), (0.8, 11000), (0.07, 1100))
    for i, (tag, ax, title, limit, unit) in enumerate(zip("abc", axes, titles, limits, ("SOH pp", "seconds", "milliseconds"), strict=True)):
        panel(ax, tag, title)
        if i > 0:
            ax.set_xscale("log")
        for y, (_, color, *metrics) in enumerate(entries):
            value = metrics[i]
            ax.scatter(value, y, color=color, s=48, zorder=3)
            label = f"{value:,.0f}" if value >= 100 else f"{value:.2f}" if i == 1 else f"{value:.3f}"
            ax.annotate(label, (value, y), xytext=(7, 0), textcoords="offset points",
                        ha="left", va="center", color=BLUE, fontsize=9)
        ax.set(xlim=limit, xlabel=unit, ylim=(3.5, -0.5))
    axes[0].set_yticks(range(len(entries)), [label for label, *_ in entries])
    note(fig, "Refit time excludes inner search. Qwen3 timings include model setup; MLP timings are for model fitting.", left=0.07)
    return fig


def severity(scores):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.8))
    fig.subplots_adjust(left=0.085, right=0.96, bottom=0.205, top=0.72, wspace=0.22)
    header(fig, "Errors as the SOH threshold decreases", "Identical held-out samples at each threshold; groups are cumulative")
    legend(fig, [(label, color, mark) for _, label, color, mark in METHODS])
    groups = ("lt_80", "lt_60", "lt_40")
    tags = []
    for band, threshold in zip(groups, (80, 60, 40), strict=True):
        counts = {int(scores[name, "pooled", band]["n"]) for name, *_ in METHODS}
        assert len(counts) == 1
        tags.append(f"< {threshold}%\n(n={counts.pop():,})")
    for tag, ax, field, title in zip("ab", axes, ("mae_pp", "rmse_pp"), ("Mean absolute error", "Root mean square error"), strict=True):
        panel(ax, tag, title)
        for name, _, color, mark in METHODS:
            y = [float(scores[name, "pooled", group][field]) for group in groups]
            ax.plot(range(3), y, marker=mark, color=color, linewidth=1.75, markersize=6)
        ax.set(xticks=range(3), xticklabels=tags, xlim=(-0.25, 2.25), ylim=(0, None), ylabel="SOH error (pp)")
        ax.grid(axis="y", color=GRID)
    note(fig, "MLP has the lowest MAE at all three thresholds. Qwen3 has the lowest RMSE below 60% and 40% SOH.")
    return fig


def boundaries():
    stats = {(row["model"], row["group"]): row for row in read_csv(AUDIT / "error_groups.csv")}
    first_n = int(stats["mlp_all10", "first"]["n"])
    total_n = int(stats["mlp_all10", "all"]["n"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.2, 5.8))
    fig.subplots_adjust(left=0.16, right=0.963, bottom=0.20, top=0.72, wspace=0.25)
    header(fig, "Large errors concentrate at workbook boundaries",
           "First cycle = earliest raw cycle in each deduplicated workbook", left=0.07)
    legend(fig, [(label, color, mark) for _, label, color, mark in METHODS], x=0.07)
    panel(a, "a", "First-cycle share")
    bars = [("Samples", 100*first_n/total_n, BLUE)]
    bars.extend((label, float(stats[name, "first"]["share_of_model_squared_error_pct"]), color)
                for name, label, color, _ in METHODS)
    for i, (_, value, color) in enumerate(bars):
        a.barh(i, value, height=0.48, color=color)
        a.text(value+2, i, f"{value:.1f}%", color=BLUE, va="center", fontsize=9.5)
    a.set(yticks=range(4), yticklabels=[label for label, *_ in bars], ylim=(3.52, -0.52),
          xlim=(0, 110), xticks=(0, 25, 50, 75, 100), xlabel="Share of samples or total squared error (%)")
    panel(b, "b", "RMSE below 40% SOH")
    groups = (("severe", "All"), ("severe_first", "First"), ("severe_nonfirst", "Non-first"))
    for offset, (model, _, color, mark) in zip((-0.12, 0, 0.12), METHODS, strict=True):
        y = [float(stats[model, group]["rmse_pp"]) for group, _ in groups]
        b.scatter(np.arange(3)+offset, y, marker=mark, color=color, s=52, zorder=3)
    b.set_yscale("log")
    b.set(xticks=range(3), xticklabels=[f"{label}\n(n={stats['mlp_all10', group]['n']})" for group, label in groups],
          xlim=(-0.38, 2.38), ylim=(0.8, 44), yticks=(1, 2, 5, 10, 20, 40),
          yticklabels=(1, 2, 5, 10, 20, 40), ylabel="RMSE (SOH pp, log scale)")
    b.grid(axis="y", color=GRID)
    with (AUDIT / "first_second_pairs.csv").open(encoding="utf-8", newline="") as handle:
        shifts = [float(row["first_minus_second_cc_start_v"]) for row in csv.DictReader(handle)]
    note(fig, f"Of {len(shifts)} paired workbook first/second cycles, {sum(v > 0 for v in shifts)} began CC charging at a higher voltage on the first cycle.", left=0.07)
    return fig


def extract_case(case_rows):
    points = []
    ordered = sorted(case_rows, key=lambda row: (row["source_file"], row["sheet"]))
    for (filename, sheet), records in groupby(ordered, key=lambda row: (row["source_file"], row["sheet"])):
        book = load_workbook(ROOT / "data/raw/calce" / filename, read_only=True, data_only=True)
        try:
            for row in records:
                cycle, first, last = row["cycle_id"], int(row["source_row_first"]), int(row["source_row_last"])
                page = book[sheet]
                assert next(page.values) == HEADERS
                native = list(page.iter_rows(min_row=first, max_row=last, values_only=True))
                assert {int(r[5]) for r in native} == {int(row["source_cycle"])}
                points.extend({"cycle_id": cycle, "workbook": filename, "sheet": sheet, "source_row": ix,
                               "time_s": r[3], "current_a": r[6]}
                              for ix, r in enumerate(native, first) if r[4] == 4)
        finally:
            book.close()
    return points


def case_figure(source, refresh):
    case_rows = {row["cycle_id"]: row for row in read_csv(AUDIT / "case_cycles.csv") if row["cycle_id"] in CASES}
    if refresh or not source.is_file():
        points = extract_case(case_rows.values())
        with source.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, tuple(points[0]))
            writer.writeheader()
            writer.writerows(points)
    points = read_csv(source)
    arrays = {key: [(float(r["time_s"]), float(r["current_a"])) for r in points if r["cycle_id"] == key] for key in CASES}
    steps = {r["cycle_id"]: r for r in read_csv(AUDIT / "raw_cycle_steps.csv") if r["step"] == "4"}
    for key, series in arrays.items():
        assert len(series) == int(steps[key]["points"])
        assert series[-1] == (float(steps[key]["last_step_time_s"]), float(steps[key]["last_current_a"]))
        assert all(a[0] < b[0] for a, b in zip(series, series[1:]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.2, 5.8))
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.21, top=0.72, wspace=0.46)
    focus = case_rows[CASES[1]]
    gap = float(focus["hours_since_previous_recorded_cycle"])
    header(fig, "CS2_36-0927  |  an abnormal charge signature",
           f"Workbook first cycle following a {gap:.2f} h gap in the recorded cycles")
    lines = (("Previous 0926", STEEL, "o"), ("First 0927", ORANGE, "s"), ("Next 0928", TEAL, "^"))
    legend(fig, lines)
    panel(a, "a", "CV current traces")
    for key, (_, color, marker) in zip(CASES, lines, strict=True):
        t, amp = zip(*arrays[key], strict=True)
        a.plot(t, amp, color=color, marker=marker, label=key, markersize=2.7, linewidth=1.4)
    a.axhline(0, color="#8D9BA6", linewidth=0.75, linestyle="--")
    a.set(xlabel="Time in CV step (s)", ylabel="Current (A)", xlim=(0, 3550), ylim=(-0.83, 1.14))
    a.grid(axis="y", color=GRID)
    last_t, last_i = arrays[CASES[1]][-1]
    a.text(465, last_i, f"{last_i:.3f} A at {last_t:.0f} s", va="center", color=ORANGE)

    panel(b, "b", "SOH for cycle 0927")
    battery_values = [("Measured", BLUE, float(focus["soh_pct"]))]
    battery_values.extend((label, color, float(focus[f"pred_{model}"])) for model, label, color, _ in METHODS)
    for y, (_, color, v) in enumerate(battery_values):
        b.scatter(v, y, s=65, color=color, zorder=3)
        b.annotate(f"{v:.2f}%", (v, y), xytext=(7, 0), textcoords="offset points", va="center", color=BLUE)
    b.set(yticks=range(len(battery_values)), yticklabels=[label for label, *_ in battery_values],
          ylim=(3.5, -0.5), xlim=(0, 100), xlabel="SOH (%)")
    note(fig, f"Discharge capacity agrees with integration: {float(focus['discharge_capacity_ah']):.6f} Ah measured and "
              f"{float(focus['discharge_integral_ah']):.6f} Ah integrated.")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--refresh-case-source", action="store_true", help="Read the raw CALCE workbooks again.")
    parser.add_argument("--audit-alignment", action="store_true", help="Requires the panel auditor on PYTHONPATH.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 10,
                         "svg.fonttype": "none", "pdf.fonttype": 42, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.linewidth": 0.75, "axes.labelcolor": BLUE,
                         "xtick.color": BLUE, "ytick.color": BLUE, "text.color": BLUE})
    _, _, manifest = load_snapshot(DEFAULT_SNAPSHOT)
    scores = comparisons()
    case_source = DEFAULT_OUTPUT / "06_case_CV_source.csv"
    case_source.parent.mkdir(parents=True, exist_ok=True)
    figures = (
        ("01_workflow", workflow(manifest, read_json(DEFAULT_SNAPSHOT / "protocol.json"))),
        ("02_inner_validation", tuning()), ("03_accuracy_cost", cost(scores)),
        ("04_low_soh", severity(scores)), ("05_workbook_boundaries", boundaries()),
        ("06_case_CS2_36_0927", case_figure(case_source, args.refresh_case_source)),
        ("07_all_models_by_battery", model_comparison(scores)),
    )
    for name, fig in figures:
        stem = args.output / name
        if args.audit_alignment and fig.axes:
            from audit_panel_alignment import require_matplotlib_panel_alignment

            require_matplotlib_panel_alignment(fig, json_out=stem.with_suffix(".alignment.json"), strict=True)
        fig.savefig(stem.with_suffix(".pdf"), dpi=300)
        fig.savefig(stem.with_suffix(".svg"), dpi=300)
        fig.savefig(stem.with_suffix(".png"), dpi=400)
        plt.close(fig)


if __name__ == "__main__":
    main()
