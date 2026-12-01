"""Encode frozen CALCE numeric fields as fixed-decimal JSONL strings."""

import argparse
from collections import Counter
import csv
from decimal import Decimal, ROUND_HALF_EVEN
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SNAPSHOT = ROOT / "data/frozen/calce_v1"
DEFAULT_OUTPUT = ROOT / "data/encoded/calce_v1/fixed_decimal_v1"
FEATURE_FORMATS = {
    "cc_time_s": ("s", 1),
    "cv_time_s": ("s", 1),
    "cc_energy_wh": ("Wh", 4),
    "cc_charge_ah": ("Ah", 5),
    "cv_charge_ah": ("Ah", 5),
    "cv_energy_wh": ("Wh", 4),
    "cc_start_v": ("V", 4),
    "cc_voltage_rise_v": ("V", 4),
    "cc_mean_voltage_v": ("V", 4),
    "cv_charge_fraction": ("fraction (0–1)", 5),
}
TARGET = "soh_pct"
TARGET_PLACES = 2


def sha256(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def load_snapshot(snapshot):
    expected = {}
    for line in (snapshot / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, path = line.split(maxsplit=1)
        expected[Path(path).name] = digest
    for name in ("features.csv", "protocol.json", "manifest.json"):
        if sha256(snapshot / name) != expected.get(name):
            raise ValueError(f"Frozen {name} failed its SHA-256 check.")
    protocol = json.loads((snapshot / "protocol.json").read_text(encoding="utf-8"))
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    if protocol["features_csv_sha256"] != expected["features.csv"] or protocol["target"] != TARGET:
        raise ValueError("The frozen cohort and target do not match the evaluation protocol.")
    feature_sets = protocol["feature_sets"]
    if set(feature_sets) != {"core3", "all10"} or set(feature_sets["all10"]) != set(FEATURE_FORMATS):
        raise ValueError("The protocol does not have the expected feature sets.")
    if not set(feature_sets["core3"]) <= set(FEATURE_FORMATS):
        raise ValueError("The core feature set contains an unknown field.")
    return expected, feature_sets, manifest


def quantize(text, places):
    value = Decimal(text)
    if not value.is_finite():
        raise ValueError(f"Non-finite numeric field {text!r}.")
    rounded = value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_EVEN)
    return format(rounded, "f"), abs(value - rounded)


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def encode(snapshot, output):
    checksums, feature_sets, snapshot_manifest = load_snapshot(snapshot)
    expected_counts = snapshot_manifest["counts"]["modeling_samples_by_battery"]
    records = {name: [] for name in feature_sets}
    targets = []
    counts = Counter()
    seen = set()
    max_errors = {field: Decimal(0) for field in (*FEATURE_FORMATS, TARGET)}
    with (snapshot / "features.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["cycle_id"]
            battery = row["battery_id"]
            if not key or key in seen or battery not in expected_counts:
                raise ValueError(f"Invalid sample key or battery for {key!r}.")
            seen.add(key)
            counts[battery] += 1
            metadata = {"cycle_id": key, "battery_id": battery}
            encoded = {}
            for field, (_, places) in FEATURE_FORMATS.items():
                encoded[field], error = quantize(row[field], places)
                max_errors[field] = max(max_errors[field], error)
            for name, fields in feature_sets.items():
                records[name].append({
                    **metadata,
                    "features": {field: encoded[field] for field in fields},
                })
            target, error = quantize(row[TARGET], TARGET_PLACES)
            max_errors[TARGET] = max(max_errors[TARGET], error)
            targets.append({**metadata, TARGET: target})
    if counts != expected_counts or len(targets) != snapshot_manifest["counts"]["modeling_samples"]:
        raise ValueError("The encoded sample counts differ from the frozen cohort.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".calce-encoding-", dir=output.parent) as temp:
        staging = Path(temp) / "encoded"
        staging.mkdir()
        for name, rows in records.items():
            write_jsonl(staging / f"{name}.jsonl", rows)
        write_jsonl(staging / "targets.jsonl", targets)
        manifest = {
            "encoding": "fixed_decimal_v1",
            "source_version": snapshot_manifest["version"],
            "source_sha256": {name: checksums[name] for name in ("features.csv", "protocol.json")},
            "representation": "Decimal strings with fixed precision in the original units, rounded half to even.",
            "fitted_statistics": False,
            "model_input_key": "features",
            "metadata_keys": ["cycle_id", "battery_id"],
            "samples": len(targets),
            "samples_by_battery": dict(counts),
            "feature_sets": feature_sets,
            "feature_formats": {
                field: {"unit": unit, "decimal_places": places,
                        "observed_max_abs_rounding_error": format(max_errors[field], "f")}
                for field, (unit, places) in FEATURE_FORMATS.items()
            },
            "target": {
                "file": "targets.jsonl", "field": TARGET, "unit": "percent",
                "decimal_places": TARGET_PLACES,
                "observed_max_abs_rounding_error_pp": format(max_errors[TARGET], "f"),
                "usage": "Join supervision by cycle_id only for eligible training or validation rows.",
                "evaluation_truth": "Use full-precision soh_pct in the frozen features.csv for metrics.",
            },
            "output_sha256": {path.name: sha256(path) for path in sorted(staging.glob("*.jsonl"))},
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        if output.exists():
            if not all(
                (output / path.name).is_file() and sha256(output / path.name) == sha256(path)
                for path in staging.iterdir()
            ):
                raise FileExistsError(f"Existing encoding differs. Use a new --output directory: {output}")
        else:
            staging.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    manifest = encode(args.snapshot, args.output)
    print(f"Encoded {manifest['samples']} samples in {args.output}.")


if __name__ == "__main__":
    main()
