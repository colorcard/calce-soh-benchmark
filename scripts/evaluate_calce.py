"""Audit the CALCE feature table and run nested leave-one-battery-out baselines."""

import argparse
import csv
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prepare_calce import CHANNELS, FEATURE_FIELDS, ROOT, write_csv

CELLS = tuple(CHANNELS)
TARGET = "soh_pct"
DEFAULT_DATA = ROOT / "data/processed/calce/features.csv"
DEFAULT_OUTPUT = ROOT / "data/processed/calce/baseline"
TRADITIONAL_OUTPUT = DEFAULT_OUTPUT.with_name("traditional_baseline")
THRESHOLDS = (80, 60, 40)
FEATURE_SETS = {
    "core3": ("cc_time_s", "cv_time_s", "cc_energy_wh"),
    "all10": FEATURE_FIELDS,
}
GRIDS = {
    "mean": [{"feature_set": "core3"}],
    "ridge": [
        {"feature_set": name, "alpha": alpha}
        for name, alpha in product(FEATURE_SETS, (0.1, 1.0, 10.0, 100.0))
    ],
    "hist_gradient_boosting": [
        {"feature_set": name, "max_leaf_nodes": leaves}
        for name, leaves in product(FEATURE_SETS, (7, 15, 31))
    ],
}
HGB_FIXED = {
    "max_iter": 200, "learning_rate": 0.08, "min_samples_leaf": 20,
    "l2_regularization": 1.0, "early_stopping": False, "random_state": 0,
}
TRADITIONAL_GRIDS = {
    "linear_regression": [{"feature_set": name} for name in FEATURE_SETS],
    "random_forest": [
        {"feature_set": name, "max_depth": depth, "min_samples_leaf": leaf}
        for name, depth, leaf in product(FEATURE_SETS, (6, None), (2, 8))
    ],
    "xgboost": [
        {"feature_set": name, "max_depth": depth, "n_estimators": trees}
        for name, depth, trees in product(FEATURE_SETS, (3, 5), (150, 300))
    ],
}
TRADITIONAL_FIXED = {
    "linear_regression": {"standardize": True, "fit_intercept": True},
    "random_forest": {
        "n_estimators": 200, "max_features": 1.0, "bootstrap": True, "n_jobs": 1,
        "random_state": 0,
    },
    "xgboost": {
        "objective": "reg:squarederror", "tree_method": "hist", "learning_rate": 0.05,
        "subsample": 0.85, "colsample_bytree": 1.0, "min_child_weight": 1,
        "n_jobs": 1, "random_state": 0,
    },
}


def load_samples(path):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    ids = np.array([row["cycle_id"] for row in rows])
    cells = np.array([row["battery_id"] for row in rows])
    x = np.array([[float(row[field]) for field in FEATURE_FIELDS] for row in rows])
    y = np.array([float(row[TARGET]) for row in rows])
    if set(cells) != set(CELLS) or len(set(ids)) != len(rows):
        raise ValueError("Expected four CALCE batteries and globally unique cycle IDs.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Feature table contains non-finite values.")
    return ids, cells, x, y


def make_protocol(path, suite="initial"):
    folds = []
    for test in CELLS:
        development = [cell for cell in CELLS if cell != test]
        folds.append({
            "test": test,
            "refit_train": development,
            "inner_folds": [
                {"validation": val, "train": [cell for cell in development if cell != val]}
                for val in development
            ],
        })
    protocol = {
        "features_csv_sha256": sha256(path.read_bytes()).hexdigest(),
        "target": TARGET,
        "thresholds_pct": list(THRESHOLDS),
        "feature_sets": {key: list(values) for key, values in FEATURE_SETS.items()},
        "candidate_grids": GRIDS,
        "fixed_settings": {
            "mean": {"strategy": "mean"},
            "ridge": {"standardize": True, "fit_intercept": True},
            "hist_gradient_boosting": HGB_FIXED,
        },
        "selection": "Minimum equal-weight mean MAE across the three inner validation batteries. "
                     "Exact ties use candidate order.",
        "refit": "Rerun the selected pipeline on all three non-test batteries. "
                 "Write scores only after all outer predictions are fixed.",
        "prediction_clipping": False,
        "fit_inputs": "Only the named charge-side features. Battery and cycle identifiers are metadata.",
        "descriptive_audit": "The pooled distribution and correlation tables are descriptive only. "
                             "The model search operates on the fixed grids and inner folds.",
        "folds": folds,
    }
    if suite == "traditional":
        protocol.update(suite=suite, candidate_grids=TRADITIONAL_GRIDS, fixed_settings=TRADITIONAL_FIXED)
    return protocol


def lock_protocol(path, output, stage, suite):
    protocol_file = output / "protocol.json"
    protocol = make_protocol(path, suite)
    if protocol_file.exists():
        with protocol_file.open(encoding="utf-8") as handle:
            if json.load(handle) != protocol:
                raise ValueError("Protocol or input has changed. Use a new output directory.")
    elif stage == "baseline":
        raise FileNotFoundError("Run the protocol stage before the baseline.")
    else:
        with protocol_file.open("x", encoding="utf-8") as handle:
            json.dump(protocol, handle, indent=2)
            handle.write("\n")
    return protocol


def severity_masks(y):
    return {
        "all": np.ones(y.shape, dtype=bool),
        **{f"lt_{level}": y < level for level in THRESHOLDS},
        "ge_80": y >= 80,
        "60_to_lt_80": (y >= 60) & (y < 80),
        "40_to_lt_60": (y >= 40) & (y < 60),
        "lt_40_band": y < 40,
    }


def diagnostics(cells, x, y, output):
    distribution = []
    correlations = []
    labels = (*FEATURE_FIELDS, TARGET)
    for scope in ("pooled", *CELLS):
        mask = np.ones(y.shape, dtype=bool) if scope == "pooled" else cells == scope
        values = y[mask]
        for band, band_mask in severity_masks(values).items():
            n = int(band_mask.sum())
            distribution.append({
                "battery_id": scope, "soh_group": band, "n": n, "total": len(values),
                "share_pct": 100 * n / len(values),
            })
        table = np.column_stack((x[mask], values))
        pearson = np.corrcoef(table, rowvar=False)
        spearman = np.corrcoef(rankdata(table, axis=0), rowvar=False)
        for i, j in combinations(range(len(labels)), 2):
            correlations.append({
                "battery_id": scope, "feature_x": labels[i], "feature_y": labels[j],
                "n": len(values), "pearson_r": float(pearson[i, j]),
                "spearman_rho": float(spearman[i, j]),
            })
    write_csv(output / "soh_distribution.csv", distribution, tuple(distribution[0]))
    write_csv(output / "correlations.csv", correlations, tuple(correlations[0]))


def build_model(name, config, fixed_settings):
    if name == "mean":
        return DummyRegressor(**fixed_settings)
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=config["alpha"],
                                                     fit_intercept=fixed_settings["fit_intercept"]))
    if name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(max_leaf_nodes=config["max_leaf_nodes"], **fixed_settings)
    if name == "linear_regression":
        return make_pipeline(StandardScaler(), LinearRegression(fit_intercept=fixed_settings["fit_intercept"]))
    if name == "random_forest":
        return RandomForestRegressor(max_depth=config["max_depth"],
                                     min_samples_leaf=config["min_samples_leaf"], **fixed_settings)
    if name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(max_depth=config["max_depth"], n_estimators=config["n_estimators"],
                            **fixed_settings)
    raise ValueError(f"Unknown baseline model {name!r}")


def baseline(ids, cells, x, y, protocol, output):
    predictions = []
    validations = []
    selections = []
    columns = {
        key: [FEATURE_FIELDS.index(name) for name in names]
        for key, names in protocol["feature_sets"].items()
    }
    for fold in protocol["folds"]:
        test = fold["test"]
        test_mask = cells == test
        development = np.isin(cells, fold["refit_train"])
        for name, grid in protocol["candidate_grids"].items():
            fixed_settings = protocol["fixed_settings"][name]
            ranked = []
            for config in grid:
                design = x[:, columns[config["feature_set"]]]
                errors = []
                for inner in fold["inner_folds"]:
                    train_mask = np.isin(cells, inner["train"])
                    val_mask = cells == inner["validation"]
                    model = build_model(name, config, fixed_settings).fit(design[train_mask], y[train_mask])
                    pred = model.predict(design[val_mask])
                    error = float(np.mean(np.abs(pred - y[val_mask])))
                    errors.append(error)
                    validations.append({
                        "test_battery": test, "model": name,
                        "train_batteries": "|".join(inner["train"]),
                        "validation_battery": inner["validation"], "n_val": int(val_mask.sum()),
                        "feature_set": config["feature_set"],
                        "config": json.dumps(config, sort_keys=True), "val_mae_pp": error,
                    })
                ranked.append((float(np.mean(errors)), config))
            score, selected = min(ranked, key=lambda item: item[0])
            design = x[:, columns[selected["feature_set"]]]
            final = build_model(name, selected, fixed_settings).fit(design[development], y[development])
            pred = final.predict(design[test_mask])
            selections.append({
                "test_battery": test, "model": name, "feature_set": selected["feature_set"],
                "config": json.dumps(selected, sort_keys=True), "inner_mean_mae_pp": score,
                "refit_batteries": "|".join(fold["refit_train"]), "n_refit": int(development.sum()),
            })
            predictions.extend({
                "row": int(i), "cycle_id": ids[i], "test_battery": test,
                "model": name, "soh_pred_pct": float(value),
            } for i, value in zip(np.flatnonzero(test_mask), pred, strict=True))

    # Outer labels are used for scoring only after all model choices and predictions.
    for row in predictions:
        truth = float(y[row.pop("row")])
        row["soh_true_pct"] = truth
        row["error_pp"] = row["soh_pred_pct"] - truth
    metrics = score_predictions(predictions)
    for filename, rows in (
        ("predictions.csv", predictions), ("metrics.csv", metrics),
        ("inner_validation.csv", validations), ("selected_configs.csv", selections),
    ):
        write_csv(output / filename, rows, tuple(rows[0]))


def score_predictions(predictions):
    """Score each sample group, with equal-battery averages for MAE/RMSE/bias."""
    rows = []
    for name in dict.fromkeys(row["model"] for row in predictions):
        entries = [row for row in predictions if row["model"] == name]
        cell = np.array([row["test_battery"] for row in entries])
        cycle_ids = np.array([row["cycle_id"] for row in entries])
        truth = np.array([row["soh_true_pct"] for row in entries], dtype=float)
        predicted = np.array([row["soh_pred_pct"] for row in entries], dtype=float)
        if not np.isfinite(truth).all() or not np.isfinite(predicted).all():
            raise ValueError(f"Non-finite targets or predictions for {name!r}")
        error = predicted - truth
        for band, band_mask in severity_masks(truth).items():
            cell_rows = []
            for scope in (*CELLS, "pooled"):
                mask = band_mask if scope == "pooled" else band_mask & (cell == scope)
                values = error[mask]
                absolute = np.abs(values)
                worst = int(absolute.argmax()) if absolute.size else None
                row = {
                    "model": name, "scope": scope, "soh_group": band, "n": len(values),
                    "n_batteries": len(set(cell[mask])),
                    "mae_pp": float(np.mean(absolute)) if len(values) else None,
                    "rmse_pp": float(np.sqrt(np.mean(values**2))) if len(values) else None,
                    "bias_pp": float(np.mean(values)) if len(values) else None,
                    "medae_pp": float(np.median(absolute)) if len(values) else None,
                    "p95_abs_error_pp": float(np.percentile(absolute, 95, method="linear")) if len(values) else None,
                    "maxae_pp": float(absolute[worst]) if worst is not None else None,
                    "maxae_cycle_id": cycle_ids[mask][worst] if worst is not None else None,
                }
                if scope != "pooled" and len(values):
                    cell_rows.append(row)
                rows.append(row)
            rows.append({
                "model": name, "scope": "battery_macro", "soh_group": band,
                "n": int(band_mask.sum()), "n_batteries": len(cell_rows),
                **{key: float(np.mean([row[key] for row in cell_rows])) if cell_rows else None
                   for key in ("mae_pp", "rmse_pp", "bias_pp")},
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("protocol", "diagnostics", "baseline", "metrics"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--suite", choices=("initial", "traditional"), default="initial")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = TRADITIONAL_OUTPUT if args.suite == "traditional" else DEFAULT_OUTPUT
    if args.stage == "metrics":
        with (args.output / "predictions.csv").open(encoding="utf-8", newline="") as handle:
            metrics = score_predictions(list(csv.DictReader(handle)))
        if not metrics:
            parser.error("The predictions file is empty.")
        write_csv(args.output / "metrics.csv", metrics, tuple(metrics[0]))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "baseline" and args.suite == "initial" and not all(
        (args.output / name).is_file() for name in ("soh_distribution.csv", "correlations.csv")
    ):
        parser.error("Run the diagnostics stage before the baseline.")
    protocol = lock_protocol(args.data, args.output, args.stage, args.suite)
    if args.stage == "protocol":
        return
    ids, cells, x, y = load_samples(args.data)
    if args.stage == "diagnostics":
        diagnostics(cells, x, y, args.output)
    else:
        baseline(ids, cells, x, y, protocol, args.output)


if __name__ == "__main__":
    main()
