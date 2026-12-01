"""Measure warmed batch-one latency on the locked CALCE outer models."""

import argparse
import csv
import gc
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

import joblib
import numpy as np
from peft import PeftModel
from threadpoolctl import threadpool_limits
import torch
from transformers import GenerationConfig

from encode_calce import ROOT
from run_calce_mlp import fit, load_inputs, numeric_predictions
from run_calce_qwen3 import (
    Job, load_adapter_base, parse_prediction, prefix_text, read_json, read_messages,
    sample_keys, splits, write_json,
)

MLP = ROOT / "runs/calce_mlp_v1"
QWEN = ROOT / "runs/calce_qwen3_formal_v1"


def choose_inputs(positions, targets, n):
    chosen = []
    for low, high in ((-np.inf, 40), (40, 60), (60, 80), (80, np.inf)):
        eligible = positions[(targets[positions] >= low) & (targets[positions] < high)]
        if len(eligible) < n:
            raise ValueError(f"Fewer than {n} cycles in SOH band [{low}, {high}).")
        offsets = np.linspace(0, len(eligible) - 1, n, dtype=int)
        chosen.extend(eligible[offsets])
    return sorted(chosen)


def timings(call, inputs, repetitions, warmups):
    for value in inputs[:warmups]:
        call(value)
    records = []
    for _ in range(repetitions):
        for value in inputs:
            start = perf_counter_ns()
            prediction = call(value)
            records.append({"ms": (perf_counter_ns() - start) / 1e6, "prediction": prediction})
    return records


def cpu_name():
    with Path("/proc/cpuinfo").open() as cpu:
        return next(line.partition(":")[2].strip() for line in cpu if line.startswith("model name"))


def run(model_dir, n, repetitions):
    ids, batteries, design, train_y, score_y, _, _ = load_inputs()
    qconfig = read_json(QWEN / "study_lock.json")["config"]
    snap, sft, manifest, folds = splits(qconfig)
    selected = read_json(QWEN / "outer_selections.json")
    with (MLP / "refits.csv").open(newline="", encoding="utf-8") as handle:
        refits = {(row["feature_set"], row["test_battery"]): row for row in csv.DictReader(handle)}
    result = {"cpu": cpu_name(), "gpu": torch.cuda.get_device_name(), "platform": platform.platform(),
              "torch": torch.__version__, "n_per_band_per_fold": n, "repetitions": repetitions,
              "warmups": 5, "batch_size": 1, "folds": []}

    for feature, choices in selected.items():
        x = design[feature]
        for battery, choice in choices.items():
            chosen = choice["selected"]
            name = f"{chosen['candidate']}_e{chosen['epoch']}"
            job = Job(feature, battery, None, {"name": name})
            qroot = QWEN / job.path
            spec = read_json(qroot / "run_config.json")
            positions = np.flatnonzero(batteries == battery)
            indices = choose_inputs(positions, score_y, n)
            keys = sample_keys(snap, sft, manifest, job)
            if [ids[i] for i in positions] != keys:
                raise ValueError(f"Inconsistent numeric and SFT sample order for {battery}.")
            chats = read_messages(sft, manifest, job.inference_file, "test_prompts", [battery])
            by_id = dict(zip(keys, chats, strict=True))
            test = [ids[i] for i in indices]

            mlp = joblib.load(MLP / f"mlp_{feature}_{battery}.joblib")
            minfo = refits[feature, battery]
            network = mlp.regressor_.named_steps["mlpregressor"]
            train = np.isin(batteries, folds[battery]["refit_train"])
            repeats = [fit(x[train], train_y[train], network.hidden_layer_sizes, network.alpha)[1]
                       for _ in range(3)]
            cpu_times = timings(lambda row: float(numeric_predictions(mlp, row)[0]),
                                [x[i:i+1] for i in indices], repetitions, 5)

            tokenizer, base = load_adapter_base(spec, model_dir)
            tokenizer.padding_side = "left"
            model = PeftModel.from_pretrained(base, qroot / "adapter").eval()
            model.config.use_cache = True
            gen = GenerationConfig(do_sample=False, max_new_tokens=spec["generation"]["max_new_tokens"],
                                   eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                                   use_cache=True)

            def predict(chat):
                inputs = tokenizer([prefix_text(tokenizer, chat)], padding=True,
                                   add_special_tokens=False, return_tensors="pt").to("cuda")
                output = model.generate(**inputs, generation_config=gen, use_model_defaults=False, do_sample=False)
                text = tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
                prediction = parse_prediction(text)[0]
                torch.cuda.synchronize()
                return prediction

            torch.cuda.synchronize()
            with torch.inference_mode():
                gpu_times = timings(predict, [by_id[k] for k in test], repetitions, 5)
            _, total = model.get_nb_trainable_parameters()
            trainable = sum(p.numel() for n, p in model.named_parameters() if ".lora_" in n)

            fit_summary = read_json(qroot / "train_summary.json")
            refit_times = [item["fit_seconds"] for item in repeats]
            result["folds"].append({
                "feature_set": feature, "battery": battery, "requested_cycle_ids": test,
                "mlp_parameters": int(minfo["parameters"]), "mlp_refit_seconds": median(refit_times),
                "mlp_refit_repeats_seconds": refit_times,
                "mlp_refit_iterations": [item["iterations"] for item in repeats], "mlp_inference": cpu_times,
                "qwen_candidate": name, "qwen_refit_seconds": fit_summary["wall_seconds_including_setup"],
                "qwen_parameters": total, "qwen_adapter_parameters": trainable,
                "qwen_refit_vram_allocated_gib": fit_summary["peak_allocated_gib"], "qwen_inference": gpu_times,
            })
            print(f"Benchmarked {feature}/{battery} on CPU and GPU", flush=True)
            del model, base, tokenizer
            gc.collect()
            torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-per-band", type=int, default=8)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        report = run(args.model_dir, args.n_per_band, args.repetitions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
