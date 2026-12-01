"""Run a small numeric MLP on the frozen CALCE nested evaluation protocol."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path
import platform
from statistics import mean
from time import perf_counter
import warnings

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from encode_calce import DEFAULT_OUTPUT as ENCODING, DEFAULT_SNAPSHOT, ROOT, load_snapshot, sha256
from evaluate_calce import score_predictions, write_csv

DEFAULT_OUTPUT = ROOT / "runs/calce_mlp_v1"
HIDDEN_LAYERS = ((16,), (32,), (32, 16))
ALPHAS = (0.01, 1.0)
SETTINGS = {
    "activation": "tanh", "solver": "lbfgs", "max_iter": 1000,
    "max_fun": 20000, "tol": 1e-6, "random_state": 42,
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def load_inputs():
    frozen_hashes, feature_sets, _ = load_snapshot(DEFAULT_SNAPSHOT)
    protocol = read_json(DEFAULT_SNAPSHOT / "protocol.json")
    encoded = read_json(ENCODING / "manifest.json")
    sft = read_json(ROOT / "data/sft/calce_v1/chat_sft_v1/manifest.json")
    hashes = encoded["output_sha256"]
    if (encoded["feature_sets"] != feature_sets or hashes != sft["encoded_sha256"]
            or any(frozen_hashes[k] != v for k, v in encoded["source_sha256"].items())
            or any(sha256(ENCODING / k) != v for k, v in hashes.items())):
        raise ValueError("Encoded inputs differ from the frozen cohort or the Qwen3 SFT encoding.")

    with (DEFAULT_SNAPSHOT / "features.csv").open(encoding="utf-8", newline="") as handle:
        cohort = list(csv.DictReader(handle))
    ids = [row["cycle_id"] for row in cohort]
    cells = np.array([row["battery_id"] for row in cohort])

    def aligned_rows(name):
        with (ENCODING / name).open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        if (len(ids) != len(set(ids)) or [r["cycle_id"] for r in rows] != ids
                or [r["battery_id"] for r in rows] != cells.tolist()):
            raise ValueError(f"Encoded rows do not match frozen cycle IDs and battery IDs: {name}")
        return rows

    design = {name: np.array([[float(r["features"][field]) for field in fields]
                              for r in aligned_rows(f"{name}.jsonl")])
              for name, fields in feature_sets.items()}
    y_train = np.array([float(r["soh_pct"]) for r in aligned_rows("targets.jsonl")])
    y_score = np.array([float(r["soh_pct"]) for r in cohort])
    return ids, cells, design, y_train, y_score, protocol, hashes


def fit(x, y, layers, alpha):
    model = TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=layers, alpha=alpha, **SETTINGS,
        )),
        transformer=StandardScaler(),
    )
    start = perf_counter()
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x, y)
    network = model.regressor_.named_steps["mlpregressor"]
    return model, {
        "parameters": sum(w.size for w in (*network.coefs_, *network.intercepts_)),
        "iterations": network.n_iter_, "fit_seconds": perf_counter() - start,
        "warnings": " | ".join(str(message.message).splitlines()[0] for message in messages),
    }


def numeric_predictions(model, x):
    values = np.round(model.predict(x), 2)
    if not np.isfinite(values).all():
        raise ValueError("MLP produced non-finite predictions.")
    return values


def run(output):
    ids, cells, design, y_train, y_score, protocol, hashes = load_inputs()
    grid = list(product(HIDDEN_LAYERS, ALPHAS))
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "study_lock.json", {
        "frozen_protocol_sha256": sha256(DEFAULT_SNAPSHOT / "protocol.json"),
        "encoded_sha256": hashes, "source_sha256": sha256(Path(__file__)),
        "feature_sets": protocol["feature_sets"], "folds": protocol["folds"],
        "selection": protocol["selection"], "grid": grid, "estimator": SETTINGS,
        "preprocessing": "StandardScaler fit on training rows for input and target separately.",
        "target": "Encoded two-decimal labels for training. Full-precision frozen labels for evaluation.",
        "predictions": "Round to two decimals. Score without clipping after all outer outputs are locked.",
        "runtime": {"python": platform.python_version(), "machine": platform.machine(),
                    "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                    "joblib": joblib.__version__, "blas_threads": 1},
    })

    validations, selections, predictions = [], [], []
    for feature, x in design.items():
        cache = {}
        for fold in protocol["folds"]:
            test = fold["test"]
            ranked = []
            for layers, alpha in grid:
                errors = []
                for inner in fold["inner_folds"]:
                    train = tuple(inner["train"])
                    val = inner["validation"]
                    key = (train, layers, alpha)
                    if key not in cache:
                        mask = np.isin(cells, train)
                        cache[key] = fit(x[mask], y_train[mask], layers, alpha)
                    model, fit_stats = cache[key]
                    mask = cells == val
                    error = float(np.abs(numeric_predictions(model, x[mask]) - y_score[mask]).mean())
                    errors.append(error)
                    validations.append({"feature_set": feature, "test_battery": test,
                                        "validation_battery": val, "train_batteries": "|".join(train),
                                        "n_val": int(mask.sum()), "layers": layers, "alpha": alpha,
                                        "val_mae_pp": error, **fit_stats})
                ranked.append((mean(errors), layers, alpha))
            score, layers, alpha = min(ranked, key=lambda candidate: candidate[0])
            selections.append({"feature_set": feature, "test_battery": test, "layers": layers,
                               "alpha": alpha, "inner_mean_mae_pp": score})
            print(f"Selected {feature}/{test}: layers={layers}, alpha={alpha}, inner MAE={score:.4f}", flush=True)

    write_csv(output / "inner_validation.csv", validations, tuple(validations[0]))
    selected_path = output / "selected_configs.csv"
    write_csv(selected_path, selections, tuple(selections[0]))
    folds = {fold["test"]: fold for fold in protocol["folds"]}
    refits = []
    for selected in selections:
        feature, test = selected["feature_set"], selected["test_battery"]
        x = design[feature]
        train = folds[test]["refit_train"]
        fit_mask = np.isin(cells, train)
        model, fit_stats = fit(x[fit_mask], y_train[fit_mask], selected["layers"], selected["alpha"])
        joblib.dump(model, output / f"mlp_{feature}_{test}.joblib")
        refits.append({**selected, "train_batteries": "|".join(train), "n_train": int(fit_mask.sum()), **fit_stats})
        test_mask = cells == test
        predictions.extend({"cycle_id": ids[index], "test_battery": test,
                            "model": f"mlp_{feature}", "soh_pred_pct": float(value)}
                           for index, value in zip(np.flatnonzero(test_mask),
                                                   numeric_predictions(model, x[test_mask]), strict=True))

    for feature in design:
        keys = [r["cycle_id"] for r in predictions if r["model"] == f"mlp_{feature}"]
        if len(keys) != len(ids) or set(keys) != set(ids):
            raise ValueError(f"Incomplete or duplicate outer predictions for {feature}.")
    write_csv(output / "refits.csv", refits, tuple(refits[0]))
    raw = output / "outer_raw_predictions.csv"
    write_csv(raw, predictions, tuple(predictions[0]))
    write_json(output / "outer_predictions_lock.json", {
        path.name: sha256(path) for path in (selected_path, raw)
    })

    truth = dict(zip(ids, y_score, strict=True))
    for row in predictions:
        row["soh_true_pct"] = float(truth[row["cycle_id"]])
        row["error_pp"] = row["soh_pred_pct"] - row["soh_true_pct"]
    scores = score_predictions(predictions)
    write_csv(output / "predictions.csv", predictions, tuple(predictions[0]))
    write_csv(output / "metrics.csv", scores, tuple(scores[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.output)
    print(f"Completed MLP evaluation in {args.output}", flush=True)


if __name__ == "__main__":
    main()
