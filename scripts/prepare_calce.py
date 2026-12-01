"""Deduplicate CALCE workbooks and build a cycle-level SOH dataset."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
from statistics import median

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
CHANNELS = {f"CS2_{number}": f"Channel_1-{number - 27:03d}" for number in range(35, 39)}
HEADERS = (
    "Data_Point", "Test_Time(s)", "Date_Time", "Step_Time(s)", "Step_Index",
    "Cycle_Index", "Current(A)", "Voltage(V)", "Charge_Capacity(Ah)",
    "Discharge_Capacity(Ah)", "Charge_Energy(Wh)", "Discharge_Energy(Wh)",
    "dV/dt(V/s)", "Internal_Resistance(Ohm)", "Is_FC_Data",
    "AC_Impedance(Ohm)", "ACI_Phase_Angle(Deg)",
)
CUTOFF_V = 2.70
CUTOFF_TOL_V = 0.02
DISCHARGE_CURRENT_A = -1.10
CURRENT_TOL_A = 0.05
INTEGRATION_ABS_TOL_AH = 0.002
INTEGRATION_REL_TOL = 0.01
SOH_JUMP_PP = 5
NEIGHBOR_CYCLES = 3

FEATURE_FIELDS = (
    "cc_time_s", "cv_time_s", "cc_energy_wh", "cc_charge_ah", "cv_charge_ah",
    "cv_energy_wh", "cc_start_v", "cc_voltage_rise_v", "cc_mean_voltage_v",
    "cv_charge_fraction",
)
KEY_FIELDS = ("cycle_id", "battery_id", "battery_cycle")
PROVENANCE_FIELDS = (
    "source_file", "sheet", "source_cycle", "source_row_first",
    "source_row_last", "started_at", "ended_at",
)


def discharge_integral(rows):
    """Integrate discharge current on the step clock, including time to first sample."""
    first = rows[0]
    integral_as = max(-first[6], 0) * first[3]
    for previous, current in zip(rows, rows[1:]):
        average_a = (max(-previous[6], 0) + max(-current[6], 0)) / 2
        integral_as += average_a * (current[3] - previous[3])
    return integral_as / 3600


def phase_gain(rows, before, column):
    return rows[-1][column] - before[column] if rows and before else None


def inspect_cycle(rows, row_first):
    phases = {}
    phase_starts = {}
    offset = 0
    repeated_step = False
    for step, samples in groupby(rows, key=lambda row: row[4]):
        phase = list(samples)
        repeated_step |= step in phases
        phases[step] = phase
        phase_starts[step] = rows[offset - 1] if offset else None
        offset += len(phase)

    cc = phases.get(2, [])
    cv = phases.get(4, [])
    dis = phases.get(7, [])
    has_cc = bool(cc) and 0.50 <= median(row[6] for row in cc) <= 0.60
    has_cv = bool(cv) and all(abs(row[7] - 4.20) <= 0.02 for row in cv)
    has_discharge = bool(dis) and median(row[6] for row in dis) < -0.05
    dis_start = phase_starts.get(7)
    dis_end_v = dis[-1][7] if has_discharge else None
    discharge_clock_valid = has_discharge and dis[0][3] >= 0 and all(
        left[3] < right[3] for left, right in zip(dis, dis[1:])
    )
    discharge_current_valid = has_discharge and all(
        abs(row[6] - DISCHARGE_CURRENT_A) <= CURRENT_TOL_A for row in dis
    )
    reached_cutoff = has_discharge and abs(dis_end_v - CUTOFF_V) <= CUTOFF_TOL_V
    complete_discharge = (
        has_discharge and len(dis) >= 2 and bool(dis_start) and
        discharge_clock_valid and discharge_current_valid and reached_cutoff
        and not repeated_step
    )
    q_meter = phase_gain(dis, dis_start, 9) if has_discharge else None
    q_integral = discharge_integral(dis) if discharge_clock_valid else None
    q_error = q_meter - q_integral if q_meter is not None and q_integral is not None else None
    integration_ok = q_error is not None and q_meter > 0 and abs(q_error) <= max(
        INTEGRATION_ABS_TOL_AH, INTEGRATION_REL_TOL * q_meter
    )
    label_valid = complete_discharge and integration_ok

    cc_charge = phase_gain(cc, phase_starts.get(2), 8) if has_cc else None
    cv_charge = phase_gain(cv, phase_starts.get(4), 8) if has_cv else None
    cc_energy = phase_gain(cc, phase_starts.get(2), 10) if has_cc else None
    cv_energy = phase_gain(cv, phase_starts.get(4), 10) if has_cv else None
    cc_time = cc[-1][3] if has_cc else None
    cv_time = cv[-1][3] if has_cv else None
    charge_values = (cc_time, cv_time, cc_charge, cv_charge, cc_energy, cv_energy)
    numeric_charge_valid = all(value is not None and value > 0 for value in charge_values)
    features_valid = (
        has_cc and has_cv and len(cc) >= 2 and len(cv) >= 2
        and numeric_charge_valid and not repeated_step
    )

    reasons = []
    if not has_discharge:
        reasons.append("no_discharge")
    elif not complete_discharge:
        reasons.append("incomplete_discharge")
    if has_discharge and not integration_ok:
        reasons.append("capacity_integral_mismatch")
    if not has_cc:
        reasons.append("missing_cc")
    elif len(cc) < 2:
        reasons.append("insufficient_cc_samples")
    if not cv:
        reasons.append("missing_cv_step")
    elif not has_cv:
        reasons.append("invalid_cv_voltage")
    elif len(cv) < 2:
        reasons.append("insufficient_cv_samples")
    if has_cc and has_cv and not numeric_charge_valid:
        reasons.append("invalid_charge_measurement")
    if repeated_step:
        reasons.append("repeated_step")

    return {
        "source_cycle": int(rows[0][5]), "source_row_first": row_first,
        "source_row_last": row_first + len(rows) - 1,
        "started_at": rows[0][2], "ended_at": rows[-1][2],
        "has_cc": has_cc, "has_cv": has_cv, "has_discharge": has_discharge,
        "cv_step_present": bool(cv),
        "cc_points": len(cc), "cv_points": len(cv), "discharge_points": len(dis),
        "discharge_end_v": dis_end_v, "discharge_cutoff_reached": reached_cutoff,
        "discharge_clock_valid": discharge_clock_valid,
        "discharge_current_valid": discharge_current_valid,
        "complete_discharge": complete_discharge, "discharge_capacity_ah": q_meter,
        "discharge_integral_ah": q_integral, "capacity_error_ah": q_error,
        "integration_ok": integration_ok, "label_valid": label_valid,
        "features_valid": features_valid, "sample_valid": label_valid and features_valid,
        "quality_issues": "|".join(reasons),
        "cc_time_s": cc_time, "cv_time_s": cv_time, "cc_energy_wh": cc_energy,
        "cc_charge_ah": cc_charge, "cv_charge_ah": cv_charge, "cv_energy_wh": cv_energy,
        "cc_start_v": cc[0][7] if has_cc else None,
        "cc_voltage_rise_v": cc[-1][7] - cc[0][7] if has_cc else None,
        "cc_mean_voltage_v": cc_energy / cc_charge if cc_energy and cc_charge else None,
        "cv_charge_fraction": cv_charge / (cc_charge + cv_charge) if features_valid else None,
    }


def workbook_rows(rows, digest):
    for row in rows:
        digest.update(repr(row).encode("ascii") + b"\n")
        yield row


def read_workbook(path):
    battery = path.parent.name
    sheet_name = CHANNELS[battery]
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = book[sheet_name].values
        if next(rows) != HEADERS:
            raise ValueError(f"Unexpected column headers in {path}")
        digest = sha256()
        cycles = []
        row_first = 2
        for _, samples in groupby(workbook_rows(rows, digest), key=lambda row: row[5]):
            cycle = inspect_cycle(list(samples), row_first)
            cycles.append(cycle)
            row_first = cycle["source_row_last"] + 1
        if not cycles or len({row["source_cycle"] for row in cycles}) != len(cycles):
            raise ValueError(f"Empty or repeated cycle blocks in {path}")
        return {
            "battery_id": battery, "source_file": f"{battery}/{path.name}",
            "sheet": sheet_name, "export_date": book["Info"]["D3"].value,
            "first_sample": cycles[0]["started_at"], "last_sample": cycles[-1]["ended_at"],
            "sample_rows": row_first - 2, "cycle_count": len(cycles),
            "channel_sha256": digest.hexdigest(), "cycles": cycles,
        }
    finally:
        book.close()


def canonical_workbooks(workbooks):
    groups = {}
    for book in sorted(workbooks, key=lambda item: (item["export_date"], item["source_file"])):
        key = (book["battery_id"], book["channel_sha256"])
        canonical = groups.setdefault(key, book["source_file"])
        book["canonical_source_file"] = canonical
        book["is_duplicate"] = canonical != book["source_file"]
    return [book for book in workbooks if not book["is_duplicate"]]


def annotate_soh(cycles):
    valid = [cycle for cycle in cycles if cycle["label_valid"]]
    if not valid:
        raise ValueError(f"No validated discharge for {cycles[0]['battery_id']}")
    baseline = valid[0]
    q0 = baseline["discharge_capacity_ah"]
    for cycle in cycles:
        cycle["q0_ah"] = q0
        cycle["q0_cycle_id"] = baseline["cycle_id"]
        capacity = cycle["discharge_capacity_ah"]
        cycle["soh_pct"] = 100 * capacity / q0 if cycle["label_valid"] else None
        cycle["soh_step_pp"] = None
        cycle["soh_local_delta_pp"] = None
        cycle["abrupt_soh_change"] = False
        cycle["local_soh_outlier"] = False
        cycle["capacity_outside_screen"] = capacity is not None and not 0 < capacity <= 1.10 * q0

    for index, cycle in enumerate(valid):
        value = cycle["soh_pct"]
        if index and cycle["battery_cycle"] - valid[index - 1]["battery_cycle"] == 1:
            jump = value - valid[index - 1]["soh_pct"]
            cycle["soh_step_pp"] = jump
            cycle["abrupt_soh_change"] = abs(jump) >= SOH_JUMP_PP
        neighbors = [
            candidate["soh_pct"] for candidate in valid[
                max(0, index - NEIGHBOR_CYCLES):index + NEIGHBOR_CYCLES + 1
            ] if 0 < abs(candidate["battery_cycle"] - cycle["battery_cycle"]) <= NEIGHBOR_CYCLES
        ]
        if len(neighbors) >= NEIGHBOR_CYCLES:
            delta = value - median(neighbors)
            cycle["soh_local_delta_pp"] = delta
            cycle["local_soh_outlier"] = abs(delta) >= SOH_JUMP_PP


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run(raw, output, workers):
    paths = []
    for battery in CHANNELS:
        books = sorted((raw / battery).glob("*.xlsx"))
        if not books:
            raise FileNotFoundError(f"No XLSX workbooks in {raw / battery}")
        paths.extend(books)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        workbooks = list(pool.map(read_workbook, paths))
    unique = canonical_workbooks(workbooks)

    grouped = defaultdict(list)
    for book in unique:
        for cycle in book["cycles"]:
            cycle.update({key: book[key] for key in ("battery_id", "source_file", "sheet")})
            grouped[book["battery_id"]].append(cycle)

    cycles = []
    summary = {"workbooks": len(workbooks), "unique_workbooks": len(unique), "batteries": {}}
    for battery, series in sorted(grouped.items()):
        series.sort(key=lambda row: (row["started_at"], row["source_file"], row["source_cycle"]))
        for index, cycle in enumerate(series, start=1):
            cycle.update(cycle_id=f"{battery}-{index:04d}", battery_cycle=index)
        annotate_soh(series)
        counts = Counter()
        for cycle in series:
            counts.update(issue for issue in cycle["quality_issues"].split("|") if issue)
        capacity_errors = sorted(
            abs(cycle["capacity_error_ah"]) for cycle in series if cycle["capacity_error_ah"] is not None
        )
        labels = [cycle for cycle in series if cycle["label_valid"]]
        count_fields = (
            "complete_discharge", "integration_ok", "label_valid", "sample_valid",
            "abrupt_soh_change", "local_soh_outlier", "capacity_outside_screen",
        )
        summary["batteries"][battery] = {
            "cycles": len(series), **{field: sum(row[field] for row in series) for field in count_fields},
            "quality_issues": dict(counts), "q0_ah": series[0]["q0_ah"],
            "q0_cycle_id": series[0]["q0_cycle_id"],
            "last_soh_pct": labels[-1]["soh_pct"],
            "last_label_cycle_id": labels[-1]["cycle_id"],
            "min_soh_pct": min(row["soh_pct"] for row in labels),
            "median_abs_capacity_error_ah": median(capacity_errors),
            "max_abs_capacity_error_ah": capacity_errors[-1],
        }
        cycles.extend(series)

    output.mkdir(parents=True, exist_ok=True)
    workbook_fields = [key for key in workbooks[0] if key != "cycles"]
    cycle_fields = (*KEY_FIELDS, *PROVENANCE_FIELDS, *(
        key for key in cycles[0] if key not in KEY_FIELDS + PROVENANCE_FIELDS
    ))
    write_csv(output / "workbooks.csv", workbooks, workbook_fields)
    write_csv(output / "cycles.csv", cycles, cycle_fields)
    write_csv(output / "features.csv", (cycle for cycle in cycles if cycle["sample_valid"]),
              (*KEY_FIELDS, *FEATURE_FIELDS, "soh_pct"))
    write_csv(output / "anomalies.csv", (cycle for cycle in cycles if any(
        cycle[field] for field in (
            "quality_issues", "abrupt_soh_change", "local_soh_outlier", "capacity_outside_screen"
        )
    )), cycle_fields)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/calce")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/calce")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.raw, args.output, args.workers)


if __name__ == "__main__":
    main()
