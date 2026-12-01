"""Audit frozen CALCE residuals by severe degradation and workbook boundaries."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
from itertools import groupby
from math import sqrt
from pathlib import Path
from statistics import mean, median

import numpy as np
from openpyxl import load_workbook

from encode_calce import DEFAULT_SNAPSHOT, ROOT, load_snapshot, sha256
from prepare_calce import HEADERS, inspect_cycle, write_csv

OUTPUT = ROOT / "runs/calce_cost_anomalies_v1"
PREDICTIONS = (
    "runs/calce_mlp_v1/predictions.csv",
    "runs/calce_qwen3_formal_v1/core3/outer_pooled/predictions.csv",
    "runs/calce_qwen3_formal_v1/all10/outer_pooled/predictions.csv",
    "data/processed/calce/traditional_baseline/predictions.csv",
)
CASE_CYCLES = ("CS2_36-0927", "CS2_37-0099", "CS2_38-0983", "CS2_36-0256")
BOOL_FLAGS = ("abrupt_soh_change", "local_soh_outlier", "capacity_outside_screen")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_table(path, rows):
    write_csv(path, rows, tuple(rows[0]))


def raw_phases(cycles):
    by_workbook = defaultdict(list)
    for row in cycles:
        by_workbook[row["source_file"], row["sheet"]].append(row)
    result = []
    for (file, sheet), subset in by_workbook.items():
        book = load_workbook(ROOT / "data/raw/calce" / file, read_only=True, data_only=True)
        try:
            end = max(int(row["source_row_last"]) for row in subset)
            raw = list(book[sheet].iter_rows(max_row=end, values_only=True))
            if raw[0] != HEADERS:
                raise ValueError(f"Unexpected raw headers in {file}.")
            for row in subset:
                key = row["cycle_id"]
                start, end = (int(row[field]) for field in ("source_row_first", "source_row_last"))
                samples = raw[start - 1:end]
                if not samples or {sample[5] for sample in samples} != {int(row["source_cycle"])}:
                    raise ValueError(f"Raw workbook index mismatch for {key}.")
                recomputed = inspect_cycle(samples, start)
                for field in ("cc_time_s", "cv_time_s", "cc_energy_wh", "discharge_capacity_ah", "discharge_integral_ah"):
                    if row[field] and not np.isclose(recomputed[field], float(row[field]), atol=1e-9, rtol=0):
                        raise ValueError(f"Raw measurement drift in {key}/{field}.")
                for step, entries in groupby(samples, key=lambda sample: sample[4]):
                    phase = list(entries)
                    result.append({"cycle_id": key, "source_file": file, "sheet": sheet, "step": step,
                                   "points": len(phase), "last_step_time_s": phase[-1][3],
                                   "first_current_a": phase[0][6], "last_current_a": phase[-1][6],
                                   "min_current_a": min(sample[6] for sample in phase),
                                   "negative_current_points": sum(sample[6] < 0 for sample in phase),
                                   "first_voltage_v": phase[0][7], "last_voltage_v": phase[-1][7]})
        finally:
            book.close()
    return result


def run(output):
    checksums, _, snapshot = load_snapshot(DEFAULT_SNAPSHOT)
    for name in ("cycles.csv", "workbooks.csv", "anomalies.csv"):
        if sha256(DEFAULT_SNAPSHOT / name) != checksums[name]:
            raise ValueError(f"Unexpected frozen checksum for {name}.")
    cycles = read_csv(DEFAULT_SNAPSHOT / "cycles.csv")
    cycle_index = {row["cycle_id"]: row for row in cycles}
    cohort = {key: row for key, row in cycle_index.items() if row["sample_valid"] == "True"}
    if len(cohort) != snapshot["counts"]["modeling_samples"]:
        raise ValueError("Cycle cohort size differs from frozen feature cohort.")
    originals = defaultdict(list)
    for row in cycles:
        originals[row["battery_id"], row["source_file"], row["sheet"]].append(row)
    valid_books = {(row["battery_id"], row["source_file"], row["sheet"])
                   for row in read_csv(DEFAULT_SNAPSHOT / "workbooks.csv") if row["is_duplicate"] == "False"}
    if set(originals) != valid_books:
        raise ValueError("Canonical workbook records do not match the cycle lineage.")
    ordered = [sorted(rows, key=lambda row: int(row["source_row_first"])) for rows in originals.values()]
    first = {rows[0]["cycle_id"] for rows in ordered}
    severe = {key for key, row in cohort.items() if float(row["soh_pct"]) < 40}
    first &= cohort.keys()
    pairs = [(rows[0], rows[1]) for rows in ordered if len(rows) >= 2
             and all(row["cycle_id"] in cohort for row in rows[:2])]
    print("Canonical workbooks", len(ordered), "valid first cycles", len(first),
          "valid first/second pairs", len(pairs), "invalid first cycle reasons",
          Counter(rows[0]["quality_issues"] for rows in ordered if rows[0]["cycle_id"] not in cohort))

    errors = defaultdict(dict)
    predictions = defaultdict(dict)
    for file in PREDICTIONS:
        for row in read_csv(ROOT / file):
            key, model = row["cycle_id"], row["model"]
            truth = float(row["soh_true_pct"])
            if (key in errors[model] or cohort[key]["battery_id"] != row["test_battery"]
                    or truth != float(cohort[key]["soh_pct"])):
                raise ValueError(f"Prediction label or cycle mismatch for {model}/{key}.")
            value = float(row["soh_pred_pct"])
            predictions[model][key] = value
            errors[model][key] = value - truth
    groups = {"all": set(cohort), "severe": severe, "first": first, "nonfirst": cohort.keys() - first,
              "severe_first": severe & first, "severe_nonfirst": severe - first,
              "nonsevere_first": first - severe, "nonsevere_nonfirst": cohort.keys() - (first | severe)}

    metrics = []
    for model, mapping in errors.items():
        if mapping.keys() != cohort.keys() or not np.isfinite(list(mapping.values())).all():
            raise ValueError(f"Incomplete predictions for {model}.")
        total_squared = sum(error ** 2 for error in mapping.values())
        for group, keys in groups.items():
            values = np.array([mapping[key] for key in sorted(keys)])
            absolute = np.abs(values)
            metrics.append({"model": model, "group": group, "n": len(values),
                            "mae_pp": absolute.mean(), "rmse_pp": sqrt(mean(values ** 2)),
                            "medae_pp": median(absolute), "p95_pp": np.percentile(absolute, 95),
                            "maxae_pp": max(absolute), "n_abs_gt_10pp": int(sum(absolute > 10)),
                            "n_abs_gt_20pp": int(sum(absolute > 20)),
                            "share_of_model_squared_error_pct": 100 * sum(values ** 2) / total_squared,
                            **{f"n_{flag}": sum(cohort[key][flag] == "True" for key in keys)
                               for flag in BOOL_FLAGS}})

    pair_fields = ("cc_time_s", "cv_time_s", "cc_energy_wh", "cc_start_v", "soh_pct")
    paired = [{"first_cycle_id": a["cycle_id"], "second_cycle_id": b["cycle_id"],
               **{f"first_minus_second_{field}": float(a[field]) - float(b[field]) for field in pair_fields}}
              for a, b in pairs]
    cases = set(CASE_CYCLES) | groups["severe_first"]
    by_position = {(row["battery_id"], int(row["battery_cycle"])): row for row in cycles}
    case_rows = {}
    for key in sorted(cases):
        record = cycle_index[key]
        battery, index = record["battery_id"], int(record["battery_cycle"])
        for neighbor in range(index - 1, index + 2):
            row = by_position[battery, neighbor]
            case_rows[row["cycle_id"]] = row

    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "error_groups.csv", metrics)
    write_table(output / "first_second_pairs.csv", paired)
    case_results = []
    for key, row in sorted(case_rows.items()):
        previous = by_position.get((row["battery_id"], int(row["battery_cycle"]) - 1))
        gap = ((datetime.fromisoformat(row["started_at"]) - datetime.fromisoformat(previous["ended_at"]))
               .total_seconds() / 3600 if previous else None)
        case_results.append({**row, "hours_since_previous_recorded_cycle": gap,
                             "is_workbook_first": key in first, "is_severe": key in severe,
                             **{f"pred_{m}": predictions[m].get(key) for m in predictions}})
    write_table(output / "case_cycles.csv", case_results)
    raw_targets = {row["cycle_id"]: row for pair in pairs for row in pair} | case_rows
    write_table(output / "raw_cycle_steps.csv", raw_phases(raw_targets.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
