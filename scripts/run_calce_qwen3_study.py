"""Run epoch-by-precision comparisons and frozen nested CALCE outer folds."""

import argparse
from copy import deepcopy
import csv
import gc
import json
from pathlib import Path
from statistics import mean

from encode_calce import ROOT, sha256
from run_calce_qwen3 import (
    Job, aggregate_outer, candidates, evaluate, predict, read_json,
    setup_job, splits, train, write_json,
)

DEFAULT_CONFIG = ROOT / "configs/calce_qwen3_formal.json"


def curve_jobs(config, folds):
    return [
        Job(feature, test, inner["validation"], candidate)
        for feature in config["data"]["feature_sets"]
        for test, fold in folds.items()
        for inner in fold["inner_folds"]
        for candidate in candidates(config).values()
    ]


def locked(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Study inputs changed. Use a distinct output directory: {path}")
    else:
        write_json(path, value)


def validate_design(config):
    limits = config["training"]
    milestones = limits["epoch_checkpoints"]
    if milestones != sorted(set(milestones)) or not milestones or milestones[-1] != limits["epochs"]:
        raise ValueError("Epoch checkpoints must be positive, increasing, and end at the training horizon.")
    if milestones[0] < 1 or limits["lr_scheduler_type"] != "constant_with_warmup" or limits["warmup_ratio"] != 0:
        raise ValueError("Comparable checkpoints require fixed-step warmup and a constant learning rate.")
    if limits["warmup_steps"] < 0 or min(limits["batch_size"], limits["gradient_accumulation_steps"]) < 1:
        raise ValueError("Invalid training batch or warmup settings.")
    features = config["data"]["feature_sets"]
    if not features or len(features) != len(set(features)):
        raise ValueError("Feature sets must be unique and non-empty.")


def run_curve(job, config, context, root, model_dir, fits):
    snapshot, sft, manifest, folds = context
    out, spec = setup_job(job, config, sft, manifest, folds[job.outer], root)
    fingerprint = (job.features, job.candidate["name"], spec["training_split"]["sha256"])
    source = fits.get(fingerprint)
    if source is None:
        print(f"Inner training curve: {job.path}", flush=True)
        train(job, spec, out, sft, manifest, model_dir)
        source = out
        fits[fingerprint] = source
    else:
        source_config = read_json(source / "run_config.json")
        for key in ("training_split", "candidate", "model", "training", "max_sequence_length"):
            if source_config[key] != spec[key]:
                raise ValueError(f"Trained checkpoint differs from the requested fit: {out}")
        if source_config["training"].get("compute_validation_loss", True):
            raise ValueError("A fit that reads validation labels during training cannot be reused.")
        locked(out / "training_reuse.json", {
            "source_run": source.relative_to(root).as_posix(),
            "training_sha256": spec["training_split"]["sha256"],
            "training_batteries": spec["training_split"]["batteries"],
        })
        print(f"Reusing identical frozen training samples from {source.relative_to(root)} for {job.path}",
              flush=True)
    gc.collect()
    for epoch in config["training"]["epoch_checkpoints"]:
        checkpoint = out / f"epoch_{epoch}"
        fitted = source / f"epoch_{epoch}"
        checkpoint_info = read_json(fitted / "checkpoint.json")
        if checkpoint_info["epoch"] != epoch:
            raise ValueError(f"Invalid checkpoint epoch in {checkpoint}.")
        checkpoint.mkdir(exist_ok=True)
        locked(checkpoint / "checkpoint.json", checkpoint_info)
        print(f"Validation at epoch {epoch}: {job.path}", flush=True)
        predict(job, spec, checkpoint, snapshot, sft, manifest, model_dir,
                training_dir=source, adapter_dir=fitted / "adapter")
        evaluate(job, checkpoint, snapshot, sft, manifest)
        gc.collect()


def collect_inner(jobs, config, root):
    records = []
    for job in jobs:
        out = root / job.path
        for epoch in config["training"]["epoch_checkpoints"]:
            current = out / f"epoch_{epoch}" / "evaluation.json"
            if not current.is_file():
                continue
            summary = read_json(current)
            if summary["split"] != "inner_validation" or summary["battery"] != job.inner:
                raise ValueError(f"Unexpected validation source in {current}.")
            scores = summary["metrics"] or {}
            records.append({
                "features": job.features, "outer_test": job.outer, "validation": job.inner,
                "candidate": job.candidate["name"], "method": job.candidate["method"], "epoch": epoch,
                "n": summary["samples"], "valid_json_n": summary["valid_json_samples"],
                "json_valid_rate": summary["coverage"],
                "out_of_range_predictions": summary["out_of_range_predictions"],
                **{key: scores.get(key) for key in ("mae_pp", "rmse_pp", "medae_pp",
                                                     "p95_abs_error_pp", "maxae_pp")},
                "evaluation": current.relative_to(root).as_posix(),
            })
    if records:
        temp = root / "inner_results.csv.part"
        with temp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=tuple(records[0]))
            writer.writeheader()
            writer.writerows(records)
        temp.replace(root / "inner_results.csv")
    return records


def select_all(jobs, config, folds, root):
    results = collect_inner(jobs, config, root)
    epochs = config["training"]["epoch_checkpoints"]
    if len(results) != len(jobs) * len(epochs):
        raise FileNotFoundError("Complete the whole inner grid before selecting outer-fold configurations.")
    chosen = {}
    for features in config["data"]["feature_sets"]:
        chosen[features] = {}
        for test, fold in folds.items():
            expected = {split["validation"] for split in fold["inner_folds"]}
            candidates_by_score = []
            for method in candidates(config):
                for epoch in epochs:
                    group = [r for r in results if (r["features"], r["outer_test"], r["candidate"], r["epoch"])
                             == (features, test, method, epoch)]
                    if len(group) != len(expected) or {r["validation"] for r in group} != expected:
                        raise ValueError(f"Incomplete or duplicate internal folds for {features}/{test}.")
                    if all(row["json_valid_rate"] == 1 and row["mae_pp"] is not None for row in group):
                        candidates_by_score.append({
                            "candidate": method, "epoch": epoch,
                            "mean_validation_mae_pp": mean(row["mae_pp"] for row in group),
                            "validation_scores": {row["validation"]: row["mae_pp"] for row in group},
                        })
            if not candidates_by_score:
                raise ValueError(f"No eligible complete predictions for {features}/{test}.")
            chosen[features][test] = {
                "selected": min(candidates_by_score, key=lambda row: row["mean_validation_mae_pp"]),
                "eligible": candidates_by_score,
            }
    locked(root / "outer_selections.json", chosen)
    return chosen


def run_outer(selected, config, context, root, model_dir):
    snapshot, sft, manifest, folds = context
    indexed = candidates(config)
    completed = {feature: [] for feature in selected}
    predictions = {}
    for feature, choices in selected.items():
        for test, choice in choices.items():
            winner = choice["selected"]
            refit = deepcopy(config)
            refit["training"]["epochs"] = winner["epoch"]
            refit["training"].pop("epoch_checkpoints")
            model = indexed[winner["candidate"]]
            job = Job(feature, test, None, {**model, "name": f"{model['name']}_e{winner['epoch']}"})
            out, spec = setup_job(job, refit, sft, manifest, folds[test], root)
            print(f"Outer refit and prediction: {job.path}", flush=True)
            train(job, spec, out, sft, manifest, model_dir)
            predict(job, spec, out, snapshot, sft, manifest, model_dir)
            raw = out / "generated.jsonl"
            predictions[raw.relative_to(root).as_posix()] = sha256(raw)
            completed[feature].append(job)
            gc.collect()

    locked(root / "outer_predictions_lock.json", predictions)
    for feature, jobs in completed.items():
        for job in jobs:
            evaluate(job, root / job.path, snapshot, sft, manifest)
        aggregate_outer(feature, jobs, context, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run"))
    parser.add_argument("--scope", choices=("comparison", "inner", "outer", "all"), default="comparison")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = read_json(args.config)
    validate_design(config)
    context = splits(config)
    _, _, manifest, folds = context
    jobs = curve_jobs(config, folds)
    pilot = config["pilot"]
    comparison = [job for job in jobs if (job.features, job.outer, job.inner)
                  == (pilot["features"], pilot["outer_test"], pilot["inner_validation"])]
    if not comparison:
        raise ValueError("The comparison split is outside the frozen experiment grid.")
    queue = [*comparison, *(job for job in jobs if job not in comparison)]
    active = comparison if args.scope == "comparison" else queue if args.scope in ("inner", "all") else []
    if args.action == "plan":
        fits = {}
        for job in active:
            sample_hash = manifest["files"][job.train_file.as_posix()]["sha256"]
            key = (job.features, job.candidate["name"], sample_hash)
            if key in fits:
                print(job.path, config["training"]["epoch_checkpoints"], f"reuse {fits[key]}")
            else:
                print(job.path, config["training"]["epoch_checkpoints"], "fit")
                fits[key] = job.path
        if args.scope in ("outer", "all"):
            for feature in config["data"]["feature_sets"]:
                for test in folds:
                    print(feature, test, "refit after inner selection")
        return

    root = args.output or ROOT / config["output"]
    root.mkdir(parents=True, exist_ok=True)
    locked(root / "study_lock.json", {
        "config": config, "source_sha256": manifest["source_sha256"], "folds": manifest["folds"],
        "selection": "Full JSON coverage, then minimum equal-weight mean validation MAE across the frozen inner batteries.",
        "training_schedule": "Same fixed warmup in steps and constant post-warmup learning rate for 1/3/5 epoch checkpoints.",
        "checkpoint_metrics": "Unclipped, parsed numeric outputs scored against frozen full-precision SOH.",
    })

    fits = {}
    for job in active:
        run_curve(job, config, context, root, args.model_dir, fits)
        collect_inner(jobs, config, root)
    if args.scope in ("outer", "all"):
        selected = select_all(jobs, config, folds, root)
        run_outer(selected, config, context, root, args.model_dir)
    print(f"{args.scope} complete.", flush=True)


if __name__ == "__main__":
    main()
