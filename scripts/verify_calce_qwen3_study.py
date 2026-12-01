"""Verify a completed formal CALCE study against the frozen cohort and protocol."""

import argparse
from collections import Counter
import csv
from hashlib import file_digest
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, median

from encode_calce import ROOT, sha256
from run_calce_qwen3 import parse_prediction, read_json, splits, write_json
from run_calce_qwen3_study import DEFAULT_CONFIG, curve_jobs


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def verify_eval(path, truth, batteries):
    result = read_json(path / "evaluation.json")
    predictions = csv_rows(path / "predictions.csv")
    keys = {key for key, (battery, _) in truth.items() if battery in batteries}
    if Counter(row["cycle_id"] for row in predictions) != Counter(keys):
        raise ValueError(f"Sample coverage mismatch in {path}.")
    absolute = []
    exact = 0
    outside_range = 0
    for row in predictions:
        battery, target = truth[row["cycle_id"]]
        prediction, is_exact = parse_prediction(row["generated"])
        if row["test_battery"] != battery or float(row["soh_true_pct"]) != target:
            raise ValueError(f"Battery or label mismatch for {row['cycle_id']}.")
        if row["valid_json"] != str(prediction is not None) or row["two_decimal_format"] != str(is_exact):
            raise ValueError(f"Output status mismatch for {row['cycle_id']}.")
        exact += is_exact
        if prediction is not None:
            if float(row["soh_pred_pct"]) != prediction:
                raise ValueError(f"Parsed numeric output mismatch for {row['cycle_id']}.")
            absolute.append(abs(prediction - target))
            outside_range += not 0 <= prediction <= 100
    if (result["samples"], result["valid_json_samples"], result["two_decimal_samples"],
            result["out_of_range_predictions"]) != (len(keys), len(absolute), exact, outside_range):
        raise ValueError(f"Prediction counts in {path} are inconsistent.")
    if not isclose(result["coverage"], len(absolute) / len(keys)):
        raise ValueError(f"JSON coverage is inconsistent in {path}.")
    if absolute:
        absolute.sort()
        index = 0.95 * (len(absolute) - 1)
        lower = int(index)
        p95 = absolute[lower] + (index - lower) * (absolute[min(lower + 1, len(absolute) - 1)] - absolute[lower])
        expected = {
            "mae_pp": mean(absolute), "rmse_pp": sqrt(mean(value**2 for value in absolute)),
            "medae_pp": median(absolute), "p95_abs_error_pp": p95, "maxae_pp": max(absolute),
        }
        if any(not isclose(result["metrics"][name], value, rel_tol=1e-10, abs_tol=1e-12)
               for name, value in expected.items()):
            raise ValueError(f"Recomputed metrics differ from {path}.")
    return result


def verify(config, root):
    snapshot, sft, manifest, folds = splits(config)
    if read_json(root / "study_lock.json")["config"] != config:
        raise ValueError("The verification config differs from the locked experiment.")
    for filename, entry in manifest["files"].items():
        with (sft / filename).open("rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"Frozen SFT checksum mismatch: {filename}")

    truth = {r["cycle_id"]: (r["battery_id"], float(r["soh_pct"]))
             for r in csv_rows(snapshot / "features.csv")}
    milestones = config["training"]["epoch_checkpoints"]
    jobs = curve_jobs(config, folds)
    inner = {}
    for job in jobs:
        job_path = root / job.path
        record = read_json(job_path / "run_config.json")
        fold = next(f for f in folds[job.outer]["inner_folds"] if f["validation"] == job.inner)
        if record["training_split"]["batteries"] != fold["train"]:
            raise ValueError(f"Unexpected training batteries for {job.path}.")
        reuse = job_path / "training_reuse.json"
        training = root / read_json(reuse)["source_run"] if reuse.exists() else job_path
        source = read_json(training / "run_config.json")
        if source["training_split"] != record["training_split"] or source["training"] != config["training"]:
            raise ValueError(f"Training checkpoint provenance mismatch for {job.path}.")
        for epoch in milestones:
            key = (job.features, job.outer, job.inner, job.candidate["name"], epoch)
            inner[key] = verify_eval(job_path / f"epoch_{epoch}", truth, {job.inner})

    selections_path = root / "outer_selections.json"
    predictions_lock_path = root / "outer_predictions_lock.json"
    selections = read_json(selections_path)
    prediction_hashes = read_json(predictions_lock_path)
    selection_time = selections_path.stat().st_mtime_ns
    lock_time = predictions_lock_path.stat().st_mtime_ns
    expected_paths = set()
    outer = {}
    expected_order = [candidate["name"] for candidate in config["candidates"]]
    for feature in config["data"]["feature_sets"]:
        outer[feature] = {}
        for battery, fold in folds.items():
            expected = [row["validation"] for row in fold["inner_folds"]]
            eligible = []
            for name in expected_order:
                for epoch in milestones:
                    results = [inner[feature, battery, val, name, epoch] for val in expected]
                    if all(result["coverage"] == 1 for result in results):
                        eligible.append((mean(r["metrics"]["mae_pp"] for r in results), name, epoch))
            _, name, epoch = min(eligible, key=lambda row: row[0])
            selected = selections[feature][battery]["selected"]
            if (selected["candidate"], selected["epoch"]) != (name, epoch):
                raise ValueError(f"Outer configuration did not come from the frozen inner folds: {feature}/{battery}.")
            path = root / feature / f"test_{battery}" / "refit" / f"{name}_e{epoch}"
            record = read_json(path / "run_config.json")
            raw = path / "generated.jsonl"
            relative = raw.relative_to(root).as_posix()
            expected_paths.add(relative)
            if (record["training_split"]["batteries"] != fold["refit_train"]
                    or record["training"]["epochs"] != epoch
                    or prediction_hashes.get(relative) != sha256(raw)
                    or not selection_time <= raw.stat().st_mtime_ns <= lock_time
                    or (path / "evaluation.json").stat().st_mtime_ns < lock_time):
                raise ValueError(f"Outer fit or locked selection timing is inconsistent for {feature}/{battery}.")
            outer[feature][battery] = verify_eval(path, truth, {battery})["samples"]
        outer[feature]["pooled"] = verify_eval(root / feature / "outer_pooled", truth, set(folds))["samples"]
    if set(prediction_hashes) != expected_paths:
        raise ValueError("Outer prediction lock does not list exactly the selected fold outputs.")
    return {"status": "verified", "inner_evaluations": len(inner), "outer_samples": outer}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = read_json(args.config)
    root = args.output or ROOT / config["output"]
    report = verify(config, root)
    write_json(root / "verification.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
