"""Run Qwen3 adapter training, deterministic inference and CALCE SOH scoring."""

import argparse
import csv
from dataclasses import dataclass
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

from encode_calce import ROOT, TARGET, load_snapshot, sha256, write_jsonl

DEFAULT_CONFIG = ROOT / "configs/calce_qwen3.json"
RESPONSE = re.compile(
    r'\{\s*"soh_pct"\s*:\s*(-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*\}'
)


@dataclass(frozen=True)
class Job:
    features: str
    outer: str
    inner: str | None
    candidate: dict

    @property
    def split(self):
        base = Path(self.features) / f"test_{self.outer}"
        return base / f"val_{self.inner}" if self.inner else base

    @property
    def path(self):
        phase = self.split if self.inner else self.split / "refit"
        return phase / self.candidate["name"]

    @property
    def train_file(self):
        return self.split / ("train.jsonl" if self.inner else "refit_train.jsonl")

    @property
    def inference_file(self):
        return self.split / ("validation.jsonl" if self.inner else "test_prompts.jsonl")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temp = path.with_suffix(".json.part")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def splits(config):
    snapshot = ROOT / config["data"]["snapshot"]
    sft = ROOT / config["data"]["sft"]
    hashes, feature_sets, snapshot_manifest = load_snapshot(snapshot)
    manifest = read_json(sft / "manifest.json")
    protocol = read_json(snapshot / "protocol.json")
    if (
        any(hashes[key] != digest for key, digest in manifest["source_sha256"].items())
        or not {"features.csv", "protocol.json"} <= manifest["source_sha256"].keys()
        or manifest["feature_sets"] != feature_sets
        or manifest["folds"] != protocol["folds"]
        or manifest["samples_by_battery"] != snapshot_manifest["counts"]["modeling_samples_by_battery"]
    ):
        raise ValueError("SFT data do not match the frozen CALCE protocol.")
    return snapshot, sft, manifest, {fold["test"]: fold for fold in protocol["folds"]}


def candidates(config):
    indexed = {candidate["name"]: candidate for candidate in config["candidates"]}
    if len(indexed) != len(config["candidates"]) or not indexed:
        raise ValueError("Candidate names must be unique and non-empty.")
    for name, candidate in indexed.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or candidate["method"] not in ("lora", "qlora"):
            raise ValueError(f"Invalid model candidate {name!r}.")
    return indexed


def verify_split(sft, manifest, path, role, batteries):
    entry = manifest["files"][path.as_posix()]
    if entry["role"] != role or entry["batteries"] != batteries:
        raise ValueError(f"Battery or role mismatch for {path}.")
    expected_count = sum(manifest["samples_by_battery"][battery] for battery in batteries)
    if entry["samples"] != expected_count or sha256(sft / path) != entry["sha256"]:
        raise ValueError(f"SFT split failed verification: {path}.")
    return entry


def read_messages(sft, manifest, path, role, batteries):
    entry = verify_split(sft, manifest, path, role, batteries)
    chats = [record["messages"] for record in rows(sft / path)]
    roles = ["system", "user", "assistant"] if role != "test_prompts" else ["system", "user"]
    if len(chats) != entry["samples"] or any([message["role"] for message in chat] != roles for chat in chats):
        raise ValueError(f"Unexpected message roles or sample count in {path}.")
    return chats


def setup_job(job, config, sft, manifest, fold, run_root):
    if job.inner:
        inner = next(split for split in fold["inner_folds"] if split["validation"] == job.inner)
        train_batteries = inner["train"]
        inference_role = "validation"
        inference_batteries = [job.inner]
    else:
        train_batteries = fold["refit_train"]
        inference_role = "test_prompts"
        inference_batteries = [job.outer]

    train_entry = verify_split(sft, manifest, job.train_file,
                               "train" if job.inner else "refit_train", train_batteries)
    infer_entry = verify_split(sft, manifest, job.inference_file, inference_role, inference_batteries)
    if job.outer in train_batteries or set(train_batteries) & set(inference_batteries):
        raise ValueError("Training and prediction batteries overlap.")
    out = run_root / job.path
    out.mkdir(parents=True, exist_ok=True)
    specification = {
        "features": job.features, "outer_test": job.outer, "inner_validation": job.inner,
        "candidate": job.candidate, "model": config["model"], "training": config["training"],
        "generation": config["generation"],
        "max_sequence_length": config["data"]["max_sequence_length"][job.features],
        "source_sha256": manifest["source_sha256"],
        "train_path": job.train_file.as_posix(), "training_split": train_entry,
        "prediction_path": job.inference_file.as_posix(), "prediction_split": infer_entry,
    }
    metadata = out / "run_config.json"
    if metadata.exists():
        if read_json(metadata) != specification:
            raise ValueError(f"Run parameters have changed for {out}. Use a new output directory.")
    else:
        write_json(metadata, specification)
    return out, specification


def prefix_text(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages[:2], tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def training_examples(tokenizer, chats, max_length):
    result = []
    for chat in chats:
        prefix = prefix_text(tokenizer, chat)
        full = tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=False, enable_thinking=False,
        )
        completion = chat[-1]["content"] + tokenizer.eos_token
        if not full.startswith(prefix) or full[len(prefix):].rstrip("\n") != completion:
            raise ValueError("Tokenizer chat template does not align the train and inference prefixes.")
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        answer_ids = tokenizer.encode(completion, add_special_tokens=False)
        ids = prefix_ids + answer_ids
        if len(ids) > max_length or not answer_ids:
            raise ValueError(f"Training sample length {len(ids)} exceeds the limit {max_length}.")
        result.append({"input_ids": ids, "labels": [-100] * len(prefix_ids) + answer_ids})
    return result


def collate_training(batch, pad_token_id, response_logits_only=False):
    import torch

    width = max(len(example["input_ids"]) for example in batch)
    width = ((width + 7) // 8) * 8
    data = {"input_ids": [], "labels": [], "attention_mask": []}
    if response_logits_only:
        # Include a prompt token before the longest response for the causal loss shift.
        keep = max(sum(label != -100 for label in example["labels"]) for example in batch) + 1
    for example in batch:
        length = len(example["input_ids"])
        pad = width - length
        if response_logits_only:
            data["input_ids"].append([pad_token_id] * pad + example["input_ids"])
            data["labels"].append(([-100] * pad + example["labels"])[-keep:])
            data["attention_mask"].append([0] * pad + [1] * length)
        else:
            data["input_ids"].append(example["input_ids"] + [pad_token_id] * pad)
            data["labels"].append(example["labels"] + [-100] * pad)
            data["attention_mask"].append([1] * length + [0] * pad)
    tensors = {key: torch.tensor(value, dtype=torch.long) for key, value in data.items()}
    if response_logits_only:
        mask = tensors["attention_mask"]
        tensors["position_ids"] = (mask.cumsum(dim=1) - 1).clamp_min(0)
        tensors["logits_to_keep"] = keep
    return tensors


def load_adapter_base(spec, model_dir, tokenizer_only=False):
    from transformers import AutoTokenizer

    path = model_dir if model_dir else spec["model"]["name"]
    model_kwargs = {"local_files_only": True} if model_dir else {"revision": spec["model"]["revision"]}
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False, **model_kwargs)
    if tokenizer.pad_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("Expected Qwen3 padding and end-of-message tokens.")
    if tokenizer_only:
        return tokenizer

    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required.")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[spec["model"]["dtype"]]
    quantized = spec["candidate"]["method"] == "qlora"
    if quantized:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
        )
    model = AutoModelForCausalLM.from_pretrained(
        path, trust_remote_code=False, use_safetensors=True, dtype=dtype, device_map={"": 0},
        attn_implementation=spec["model"]["attention"], **model_kwargs,
    )
    return tokenizer, model


def train(job, spec, out, sft, manifest, model_dir):
    import shutil
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
    from transformers.trainer_utils import get_last_checkpoint

    adapter = out / "adapter"
    settings = spec["training"]
    milestones = settings.get("epoch_checkpoints", [])
    if (out / "train_summary.json").is_file() and (adapter / "adapter_model.safetensors").is_file():
        if any(not (out / f"epoch_{epoch}/adapter/adapter_model.safetensors").is_file()
               for epoch in milestones):
            raise FileNotFoundError(f"Completed run has missing epoch checkpoints: {out}")
        print(f"Training already complete: {out}", flush=True)
        return

    start = perf_counter()
    candidate = spec["candidate"]
    train_chats = read_messages(sft, manifest, job.train_file, spec["training_split"]["role"],
                                spec["training_split"]["batteries"])
    val_chats = (
        read_messages(sft, manifest, job.inference_file, "validation", [job.inner])
        if job.inner and settings.get("compute_validation_loss", True) else None
    )
    set_seed(settings["seed"])
    torch.cuda.reset_peak_memory_stats()
    tokenizer, model = load_adapter_base(spec, model_dir)
    model.config.use_cache = False
    if candidate["method"] == "qlora":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = get_peft_model(model, LoraConfig(
        r=candidate["rank"], lora_alpha=candidate["alpha"], lora_dropout=candidate["dropout"],
        target_modules=candidate["target_modules"], bias="none", task_type="CAUSAL_LM",
    ))
    if settings["gradient_checkpointing"]:
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    maximum = spec["max_sequence_length"]
    train_data = training_examples(tokenizer, train_chats, maximum)
    val_data = training_examples(tokenizer, val_chats, maximum) if val_chats is not None else None

    def collate(batch):
        return collate_training(batch, tokenizer.pad_token_id, settings.get("response_logits_only", False))

    checkpoint_dir = out / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    eval_strategy = "epoch" if val_data is not None else "no"
    callbacks = []
    if milestones:
        class SaveEpochAdapters(TrainerCallback):
            def on_save(self, args, state, control, **kwargs):
                epoch = round(state.epoch)
                if epoch in milestones and abs(state.epoch - epoch) < 1e-6:
                    source = checkpoint_dir / f"checkpoint-{state.global_step}"
                    target = out / f"epoch_{epoch}" / "adapter"
                    target.mkdir(parents=True, exist_ok=True)
                    for name in ("adapter_config.json", "adapter_model.safetensors"):
                        temporary = target / f"{name}.part"
                        shutil.copyfile(source / name, temporary)
                        temporary.replace(target / name)
                    write_json(target.parent / "checkpoint.json", {"epoch": epoch, "step": state.global_step})
                    print(f"Saved epoch {epoch} adapter in {target}", flush=True)
        callbacks.append(SaveEpochAdapters())
    trainer = Trainer(
        model=model, train_dataset=train_data, eval_dataset=val_data, data_collator=collate,
        processing_class=tokenizer, callbacks=callbacks,
        args=TrainingArguments(
            output_dir=str(checkpoint_dir), num_train_epochs=settings["epochs"],
            per_device_train_batch_size=settings["batch_size"],
            per_device_eval_batch_size=settings["batch_size"],
            gradient_accumulation_steps=settings["gradient_accumulation_steps"],
            gradient_checkpointing=settings["gradient_checkpointing"],
            gradient_checkpointing_kwargs={"use_reentrant": False},
            learning_rate=candidate["learning_rate"], warmup_ratio=settings["warmup_ratio"],
            warmup_steps=settings.get("warmup_steps", 0),
            lr_scheduler_type=settings.get("lr_scheduler_type", "linear"),
            weight_decay=settings["weight_decay"], optim="adamw_torch", seed=settings["seed"],
            bf16=spec["model"]["dtype"] == "bfloat16", fp16=spec["model"]["dtype"] == "float16",
            eval_strategy=eval_strategy, save_strategy="epoch", save_total_limit=1,
            prediction_loss_only=True, remove_unused_columns=False, label_names=["labels"],
            logging_steps=settings["logging_steps"], logging_first_step=True,
            report_to=[], disable_tqdm=True,
        ),
    )
    result = trainer.train(resume_from_checkpoint=get_last_checkpoint(str(checkpoint_dir)))
    trainer.save_model(str(adapter))
    torch.cuda.synchronize()
    summary = {
        "train_samples": len(train_data), "validation_samples": len(val_data) if val_data else 0,
        "optimizer_steps": trainer.state.global_step, "train_metrics": result.metrics,
        "history": trainer.state.log_history, "wall_seconds_including_setup": perf_counter() - start,
        "input_tokens_per_epoch": sum(len(row["input_ids"]) for row in train_data),
        "max_sequence_tokens_observed": max(len(row["input_ids"]) for row in train_data),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "gpu": torch.cuda.get_device_name(), "torch_cuda": torch.version.cuda,
        "packages": {name: version(name) for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate")},
    }
    if not isfinite(float(result.metrics["train_loss"])):
        raise RuntimeError("Training produced a non-finite loss.")
    if any(not (out / f"epoch_{epoch}/adapter/adapter_model.safetensors").is_file()
           for epoch in milestones):
        raise FileNotFoundError(f"Training did not save all requested checkpoints: {out}")
    write_json(out / "train_summary.json", summary)
    if not settings.get("keep_optimizer_checkpoints_after_training", True):
        shutil.rmtree(checkpoint_dir)
    print(f"Adapter and training summary saved in {out}", flush=True)


def sample_keys(snapshot, sft, manifest, job):
    battery = job.inner or job.outer
    with (snapshot / "features.csv").open(encoding="utf-8", newline="") as handle:
        keys = [record["cycle_id"] for record in csv.DictReader(handle) if record["battery_id"] == battery]
    if not job.inner:
        index = Path("test_index") / f"{battery}.jsonl"
        verify_split(sft, manifest, index, "test_index", [battery])
        expected = [{"row_index": index, "cycle_id": key, "battery_id": battery}
                    for index, key in enumerate(keys)]
        if rows(sft / index) != expected:
            raise ValueError(f"Test index mismatch for {battery}.")
    return keys


def predict(job, spec, out, snapshot, sft, manifest, model_dir, training_dir=None, adapter_dir=None):
    import torch
    from peft import PeftModel
    from transformers import GenerationConfig

    prediction_path = out / "generated.jsonl"
    inference_record = out / "inference_summary.json"
    if prediction_path.is_file() and inference_record.is_file():
        saved = read_json(inference_record)
        if saved.get("decoding") == "greedy" and saved.get("generated_sha256") == sha256(prediction_path):
            print(f"Inference already complete: {out}", flush=True)
            return
    if training_dir is None:
        training_dir = out
    adapter_dir = adapter_dir or out / "adapter"
    if not (training_dir / "train_summary.json").is_file() or not (adapter_dir / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Train the adapter before inference: {out}")
    battery = job.inner or job.outer
    chats = read_messages(sft, manifest, job.inference_file, spec["prediction_split"]["role"], [battery])
    keys = sample_keys(snapshot, sft, manifest, job)
    if len(keys) != len(chats):
        raise ValueError("Inference rows do not align with the frozen IDs.")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    tokenizer, base = load_adapter_base(spec, model_dir)
    tokenizer.padding_side = "left"
    model = PeftModel.from_pretrained(base, adapter_dir).eval()
    model.config.use_cache = True
    gen = GenerationConfig(
        do_sample=False, max_new_tokens=spec["generation"]["max_new_tokens"],
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )

    batch_size = spec["generation"]["batch_size"]
    predictions = []
    with torch.inference_mode():
        for offset in range(0, len(chats), batch_size):
            batch = [prefix_text(tokenizer, chat) for chat in chats[offset:offset + batch_size]]
            inputs = tokenizer(batch, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
            width = inputs["input_ids"].shape[1]
            if width > spec["max_sequence_length"]:
                raise ValueError(f"Inference prompt exceeds the sequence limit: {width} tokens.")
            output = model.generate(
                **inputs, generation_config=gen, use_model_defaults=False, do_sample=False,
            )
            for index, generated in enumerate(tokenizer.batch_decode(output[:, width:], skip_special_tokens=True), offset):
                predictions.append({"row_index": index, "cycle_id": keys[index],
                                    "battery_id": battery, "generated": generated})
            if (offset // batch_size + 1) % 10 == 0:
                print(f"Predicted {len(predictions)}/{len(chats)} samples", flush=True)
    torch.cuda.synchronize()
    temp = prediction_path.with_suffix(".jsonl.part")
    write_jsonl(temp, predictions)
    temp.replace(prediction_path)
    write_json(inference_record, {
        "decoding": "greedy", "generated_sha256": sha256(prediction_path),
        "samples": len(predictions), "wall_seconds_including_setup": perf_counter() - start,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    })


def parse_prediction(text):
    match = RESPONSE.fullmatch(text.strip())
    value = float(match.group(1)) if match else None
    if value is None or not isfinite(value):
        return None, False
    exact = re.fullmatch(r"-?(?:0|[1-9][0-9]*)\.[0-9]{2}", match.group(1)) is not None
    return value, exact


def evaluate(job, out, snapshot, sft, manifest):
    battery = job.inner or job.outer
    keys = sample_keys(snapshot, sft, manifest, job)
    prediction_path = out / "generated.jsonl"
    saved = read_json(out / "inference_summary.json")
    if saved.get("decoding") != "greedy" or saved.get("generated_sha256") != sha256(prediction_path):
        raise ValueError("Re-run prediction to obtain verified greedy generations.")
    generated = rows(prediction_path)
    with (snapshot / "features.csv").open(encoding="utf-8", newline="") as handle:
        truth = {row["cycle_id"]: float(row[TARGET]) for row in csv.DictReader(handle)
                 if row["battery_id"] == battery}
    results = []
    for index, (key, row) in enumerate(zip(keys, generated, strict=True)):
        if (row["row_index"], row["cycle_id"], row["battery_id"]) != (index, key, battery):
            raise ValueError("Generated samples and frozen truth do not align.")
        prediction, exact = parse_prediction(row["generated"])
        target = truth[key]
        results.append({
            "cycle_id": key, "test_battery": battery, "model": job.candidate["name"],
            "soh_pred_pct": prediction, "soh_true_pct": target,
            "error_pp": prediction - target if prediction is not None else None,
            "valid_json": prediction is not None, "two_decimal_format": exact,
            "generated": row["generated"],
        })
    score_and_save(out, results, {
        "split": "inner_validation" if job.inner else "outer_test", "battery": battery,
    })


def score_and_save(out, results, metadata):
    from evaluate_calce import score_predictions, write_csv

    valid = [row for row in results if row["valid_json"]]
    metrics = score_predictions(valid)
    summary = {
        **metadata, "samples": len(results), "valid_json_samples": len(valid),
        "two_decimal_samples": sum(row["two_decimal_format"] for row in results),
        "out_of_range_predictions": sum(not 0 <= row["soh_pred_pct"] <= 100 for row in valid),
        "coverage": len(valid) / len(results),
        "mae_is_computed_on": "all samples" if len(valid) == len(results) else "valid JSON predictions only",
        "metrics": next((row for row in metrics if row["scope"] == "pooled" and row["soh_group"] == "all"), None),
    }
    write_csv(out / "predictions.csv", results, tuple(results[0]))
    if metrics:
        write_csv(out / "metrics.csv", metrics, tuple(metrics[0]))
    write_json(out / "evaluation.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def aggregate_outer(feature, completed, context, run_root):
    snapshot, sft, manifest, folds = context
    predictions = []
    for job in completed:
        path = run_root / job.path / "predictions.csv"
        keys = sample_keys(snapshot, sft, manifest, job)
        with path.open(encoding="utf-8", newline="") as handle:
            for key, row in zip(keys, csv.DictReader(handle), strict=True):
                if row["cycle_id"] != key or row["test_battery"] != job.outer:
                    raise ValueError(f"Outer predictions do not align for {job.path}.")
                row["selected_candidate"] = row["model"]
                row["model"] = f"qwen3_{feature}"
                row["valid_json"] = row["valid_json"] == "True"
                row["two_decimal_format"] = row["two_decimal_format"] == "True"
                for column in ("soh_pred_pct", "soh_true_pct", "error_pp"):
                    row[column] = float(row[column]) if row[column] else None
                predictions.append(row)
    if len({row["cycle_id"] for row in predictions}) != manifest["sample_count"]:
        raise ValueError("Out-of-fold predictions do not cover the frozen dataset exactly once.")
    output = run_root / feature / "outer_pooled"
    output.mkdir(exist_ok=True)
    score_and_save(output, predictions, {"split": "pooled_outer_test", "test_batteries": list(folds)})


def run_job(action, job, config, context, run_root, model_dir):
    snapshot, sft, manifest, folds = context
    out, spec = setup_job(job, config, sft, manifest, folds[job.outer], run_root)
    print(f"{action}: {job.path}", flush=True)
    if action in ("run", "train"):
        train(job, spec, out, sft, manifest, model_dir)
    if action in ("run", "predict"):
        predict(job, spec, out, snapshot, sft, manifest, model_dir)
    if action in ("run", "evaluate"):
        evaluate(job, out, snapshot, sft, manifest)


def select_candidate(feature, test, pool, config, context, run_root):
    snapshot, sft, manifest, folds = context
    fold = folds[test]
    rankings = []
    for candidate in pool:
        errors = []
        for inner in fold["inner_folds"]:
            job = Job(feature, test, inner["validation"], candidate)
            out, _ = setup_job(job, config, sft, manifest, fold, run_root)
            result = read_json(out / "evaluation.json")
            if result["coverage"] != 1 or result["metrics"] is None:
                print(f"Candidate {candidate['name']} ineligible: incomplete numeric predictions in {job.path}")
                break
            errors.append(result["metrics"]["mae_pp"])
        if len(errors) == len(fold["inner_folds"]):
            rankings.append((mean(errors), candidate))
    if not rankings:
        raise ValueError(f"No candidates had complete validation predictions for {feature}/{test}.")
    mae, candidate = min(rankings, key=lambda item: item[0])
    path = run_root / feature / f"test_{test}" / "selection.json"
    write_json(path, {"mean_validation_mae_pp": mae, "selected": candidate["name"],
                      "candidates": [{"name": cand["name"], "mae_pp": score} for score, cand in rankings]})
    return candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "train", "predict", "evaluate"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--scope", choices=("pilot", "inner", "outer", "all"), default="pilot",
                        help="pilot runs one inner split. outer requires completed inner results.")
    parser.add_argument("--features", nargs="+", choices=("core3", "all10"))
    parser.add_argument("--outer-test", nargs="+", metavar="BATTERY")
    parser.add_argument("--model-dir", type=Path, help="Local copy of the configured Qwen checkpoint.")
    parser.add_argument("--output", type=Path, help="Separate run root for changed settings or seeds.")
    args = parser.parse_args()
    config = read_json(args.config)
    context = splits(config)
    _, _, manifest, folds = context
    run_root = args.output or ROOT / config["output"]
    indexed = candidates(config)
    pilot = config["pilot"]
    if args.scope == "pilot":
        if args.features or args.outer_test:
            parser.error("Set pilot.features/outer_test/inner_validation in the config for a different pilot.")
        jobs = [Job(pilot["features"], pilot["outer_test"], pilot["inner_validation"], indexed[pilot["candidate"]])]
    else:
        features = args.features or config["data"]["feature_sets"]
        outer = args.outer_test or list(folds)
        if len(set(features)) != len(features) or len(set(outer)) != len(outer):
            parser.error("Feature sets and outer test batteries must be unique.")
        jobs = [
            Job(feature, test, inner["validation"], candidate)
            for feature in features for test in outer for inner in folds[test]["inner_folds"]
            for candidate in indexed.values()
        ] if args.scope in ("inner", "all") else []

    if args.action == "plan":
        for job in jobs:
            print(job.path, manifest["files"][job.train_file.as_posix()]["samples"],
                  manifest["files"][job.inference_file.as_posix()]["samples"])
        if args.scope in ("outer", "all"):
            for feature in features:
                for test in outer:
                    print(f"{feature}/test_{test}/refit", "(after inner validation selection)")
        return

    for job in jobs:
        run_job(args.action, job, config, context, run_root, args.model_dir)
    if args.scope in ("outer", "all"):
        for feature in features:
            completed = []
            for test in outer:
                selected = select_candidate(feature, test, indexed.values(), config, context, run_root)
                job = Job(feature, test, None, selected)
                run_job(args.action, job, config, context, run_root, args.model_dir)
                completed.append(job)
            if set(outer) == set(folds) and args.action in ("run", "evaluate"):
                aggregate_outer(feature, completed, context, run_root)


if __name__ == "__main__":
    main()
