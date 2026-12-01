"""Materialize nested CALCE Chat SFT splits from the fixed-decimal encodings."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from encode_calce import (
    DEFAULT_OUTPUT as DEFAULT_ENCODING,
    DEFAULT_SNAPSHOT,
    FEATURE_FORMATS,
    ROOT,
    TARGET,
    TARGET_PLACES,
    load_snapshot,
    quantize,
    sha256,
    write_jsonl,
)

DEFAULT_OUTPUT = ROOT / "data/sft/calce_v1/chat_sft_v1"
FIELD_DESCRIPTIONS = {
    "cc_time_s": "恒流充电时间，单位 s",
    "cv_time_s": "恒压充电时间，单位 s",
    "cc_energy_wh": "恒流充电阶段的能量增量，单位 Wh",
    "cc_charge_ah": "恒流充电阶段的充入容量，单位 Ah",
    "cv_charge_ah": "恒压充电阶段的充入容量，单位 Ah",
    "cv_energy_wh": "恒压充电阶段的能量增量，单位 Wh",
    "cc_start_v": "恒流充电首个采样点的电压，单位 V",
    "cc_voltage_rise_v": "恒流充电末端电压与首个采样点电压之差，单位 V",
    "cc_mean_voltage_v": "恒流充电能量增量除以该阶段充入容量，单位 V",
    "cv_charge_fraction": "恒压充入容量占恒流与恒压充入容量之和的比例，范围 0 到 1",
}
USER_PREFIX = "当前循环的充电特征\n"


def system_prompt(fields):
    definitions = "\n".join(f"- {field} 表示{FIELD_DESCRIPTIONS[field]}。" for field in fields)
    return (
        "根据输入的当前循环充电特征，估计锂离子电池的健康状态（SOH）。"
        "SOH 为本循环的有效放电容量除以该电池的初始有效放电容量，再乘以 100。\n"
        f"输入字段及单位\n{definitions}\n"
        "输出一个 JSON 对象，唯一字段为 soh_pct，其值为保留两位小数的百分数数值。"
    )


def load_jsonl(path, expected_hash, payload_key, source, expected_values):
    if sha256(path) != expected_hash:
        raise ValueError(f"Encoding checksum mismatch: {path}")
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            key = record["cycle_id"]
            if (
                set(record) != {"cycle_id", "battery_id", payload_key}
                or key in rows
                or key not in source
                or record["battery_id"] != source[key]["battery_id"]
                or record[payload_key] != expected_values[key]
            ):
                raise ValueError(f"Invalid encoded record {key!r} in {path.name}.")
            rows[key] = record[payload_key]
    if rows.keys() != source.keys():
        raise ValueError(f"Sample set mismatch in {path.name}.")
    return rows


def load_inputs(snapshot, encoding):
    checksums, feature_sets, snapshot_manifest = load_snapshot(snapshot)
    protocol = json.loads((snapshot / "protocol.json").read_text(encoding="utf-8"))
    enc = json.loads((encoding / "manifest.json").read_text(encoding="utf-8"))
    source_hashes = {name: checksums[name] for name in ("features.csv", "protocol.json")}
    if (
        enc["source_version"] != snapshot_manifest["version"]
        or enc["source_sha256"] != source_hashes
        or enc["feature_sets"] != feature_sets
        or enc["target"]["decimal_places"] != TARGET_PLACES
    ):
        raise ValueError("The numeric encodings do not match the frozen protocol.")
    with (snapshot / "features.csv").open(encoding="utf-8", newline="") as handle:
        source = {row["cycle_id"]: row for row in csv.DictReader(handle)}
    by_battery = defaultdict(list)
    for key, row in source.items():
        by_battery[row["battery_id"]].append(key)
    expected_counts = snapshot_manifest["counts"]["modeling_samples_by_battery"]
    if {battery: len(keys) for battery, keys in by_battery.items()} != expected_counts:
        raise ValueError("The frozen cohort does not match the battery sample counts.")

    features = {}
    for name, fields in feature_sets.items():
        filename = f"{name}.jsonl"
        expected = {
            key: {field: quantize(row[field], FEATURE_FORMATS[field][1])[0] for field in fields}
            for key, row in source.items()
        }
        features[name] = load_jsonl(encoding / filename, enc["output_sha256"][filename],
                                    "features", source, expected)
    filename = "targets.jsonl"
    expected = {key: quantize(row[TARGET], TARGET_PLACES)[0] for key, row in source.items()}
    targets = load_jsonl(encoding / filename, enc["output_sha256"][filename], TARGET, source, expected)
    return protocol, by_battery, features, targets, source_hashes, enc


def validate_folds(folds, batteries):
    test_batteries = [fold["test"] for fold in folds]
    if len(test_batteries) != len(batteries) or set(test_batteries) != batteries:
        raise ValueError("Expected one outer test fold per battery.")
    for fold in folds:
        development = set(fold["refit_train"])
        val_batteries = [inner["validation"] for inner in fold["inner_folds"]]
        if (
            development != batteries - {fold["test"]}
            or len(fold["refit_train"]) != len(development)
            or set(val_batteries) != development
            or len(val_batteries) != len(development)
        ):
            raise ValueError(f"Invalid outer split for {fold['test']}.")
        for inner in fold["inner_folds"]:
            if set(inner["train"]) != development - {inner["validation"]} or len(inner["train"]) != 2:
                raise ValueError(f"Invalid inner split for {fold['test']}.")


def examples(batteries, by_battery, system, features, targets=None):
    for battery in batteries:
        for key in by_battery[battery]:
            content = USER_PREFIX + json.dumps(features[key], ensure_ascii=False, separators=(",", ":"))
            messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
            if targets is not None:
                # Formatting the validated decimal directly preserves trailing zeros as a JSON number.
                messages.append({"role": "assistant", "content": f'{{"soh_pct":{targets[key]}}}'})
            yield {"messages": messages}


def build(snapshot, encoding, output):
    protocol, by_battery, features, targets, source_hashes, enc = load_inputs(snapshot, encoding)
    validate_folds(protocol["folds"], set(by_battery))

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".calce-chat-", dir=output.parent) as temp:
        staging = Path(temp) / "chat"
        staging.mkdir()
        files = {}

        def emit(path, rows, batteries, role):
            destination = staging / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            write_jsonl(destination, rows)
            files[path.as_posix()] = {
                "role": role,
                "batteries": list(batteries),
                "samples": sum(len(by_battery[battery]) for battery in batteries),
                "sha256": sha256(destination),
            }

        for fold in protocol["folds"]:
            test = fold["test"]
            index_rows = ({"row_index": index, "cycle_id": key, "battery_id": test}
                          for index, key in enumerate(by_battery[test]))
            emit(Path("test_index") / f"{test}.jsonl", index_rows, [test], "test_index")
            for name, fields in protocol["feature_sets"].items():
                base = Path(name) / f"test_{test}"
                system = system_prompt(fields)
                refit = fold["refit_train"]
                emit(base / "refit_train.jsonl",
                     examples(refit, by_battery, system, features[name], targets), refit, "refit_train")
                emit(base / "test_prompts.jsonl",
                     examples([test], by_battery, system, features[name]), [test], "test_prompts")
                for inner in fold["inner_folds"]:
                    validation = [inner["validation"]]
                    train = inner["train"]
                    split = base / f"val_{validation[0]}"
                    emit(split / "train.jsonl",
                         examples(train, by_battery, system, features[name], targets), train, "train")
                    emit(split / "validation.jsonl",
                         examples(validation, by_battery, system, features[name], targets),
                         validation, "validation")

        manifest = {
            "version": "chat_sft_v1",
            "snapshot": enc["source_version"],
            "encoding": enc["encoding"],
            "source_sha256": source_hashes,
            "encoded_sha256": enc["output_sha256"],
            "sample_count": sum(map(len, by_battery.values())),
            "samples_by_battery": {battery: len(keys) for battery, keys in by_battery.items()},
            "feature_sets": protocol["feature_sets"],
            "folds": protocol["folds"],
            "prompts": {name: system_prompt(fields) for name, fields in protocol["feature_sets"].items()},
            "training_format": "messages with system, user, assistant roles",
            "test_format": "messages with system and user roles",
            "assistant_output": {"key": TARGET, "unit": "percent", "decimal_places": TARGET_PLACES},
            "test_index": "Match test_prompts.jsonl rows to test_index/<battery>.jsonl by 0-based row_index.",
            "evaluation_truth": "Join cycle_id to full-precision soh_pct in the frozen features.csv.",
            "files": files,
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        if output.exists():
            paths = [*files, "manifest.json"]
            if not all((output / key).is_file() and sha256(output / key) == sha256(staging / key)
                       for key in paths):
                raise FileExistsError(f"Existing dataset differs. Use a new --output directory: {output}")
        else:
            staging.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--encoding", type=Path, default=DEFAULT_ENCODING)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    manifest = build(args.snapshot, args.encoding, args.output)
    print(f"Built {len(manifest['files'])} JSONL files from {manifest['sample_count']} unique samples.")


if __name__ == "__main__":
    main()
