"""Fine-tune tensor adapters on commonsense-170k and evaluate on the 8 eval sets.

Example:
    python experiments/exp_peft.py --run-id exp_peft --learning-rate 2e-4 --seeds 0 1
    python experiments/exp_peft.py --run-id lora_32 --configs configs/peft_configs/lora_32.yaml

Outputs: runs/<run-id>/seed_<seed>/<config>/.

Use --no-eval to train and validate on commonsense-170k only.
"""

import argparse
import gc
import json
import math
import re
import statistics
import time
import traceback
from importlib.metadata import version
from pathlib import Path

import torch
from exp_train import REPO, WORKSPACE, atomic_yaml, environment, read_yaml, trim_metrics
from peft import LoraConfig, PeftModel, get_peft_model
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from transformers.utils.hub import resolve_revision
from transformers.utils.import_utils import enable_tf32

from tensors.data.datasets import CSDataset, make_data_collator
from tensors.data.utils import (
    dataset_map,
    gen_max_new_token_map,
    task_map,
    token_length_map,
)
from tensors.tensor_adapters import TensorAdapterConfig

DATASET = "common_170k"
EVAL_SETS = tuple(name for name in dataset_map if name != DATASET)
CONFIG_DIR = REPO / "configs" / "peft_configs"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "up_proj", "down_proj"]
DEFAULTS = {
    "base_model": "unsloth/Llama-3.2-1B",
    "revision": "",
    "device": "cuda",
    "dtype": "bfloat16",
    "training_ratio": 1.0,
    "epochs": 3,
    "batch_size": 8,
    "eval_batch_size": 8,
    "generation_batch_size": 8,
    "generation_beams": 4,
    "gradient_accumulation_steps": 16,
    "gradient_checkpointing": False,
    "learning_rate": 2e-4,
    "warmup_steps": 0.05,
    "weight_decay": 0.1,
    "max_grad_norm": 1.0,
    "lr_scheduler_type": "cosine",
    "compile": True,
    "compile_mode": "default",
    "tf32": True,
    "eval_steps": 80,
    "logging_steps": 1,
}


class CastOutputToFloat(nn.Sequential):
    def forward(self, inputs):
        return super().forward(inputs).float()


class LogMetrics(TrainerCallback):
    def __init__(self, path, log):
        self.path = path
        self.log = log

    def on_log(self, args, state, control, logs=None, **kwargs):
        line = json.dumps({"iter": state.global_step, **logs})
        with self.path.open("a", encoding="utf-8") as file:
            file.write(line + "\n")
        self.log(line, console=False)


def adapter_config(config):
    name = config["name"]
    params = {key: value for key, value in config.items() if key != "name"}
    common = {"task_type": "CAUSAL_LM", "target_modules": TARGET_MODULES.copy()}
    if name == "lora":
        return LoraConfig(**common, **params)
    if name not in {"kron", "tt", "ttm"} or set(params.get("layer_configs", {})) != set(
        TARGET_MODULES
    ):
        raise ValueError(
            "Each tensor config must specify modes for all five projections"
        )
    return TensorAdapterConfig(name=name, **common, **params)


def load_base(settings, revision):
    model = AutoModelForCausalLM.from_pretrained(
        settings["base_model"],
        revision=revision,
        dtype=getattr(torch, settings["dtype"]),
    )
    for param in model.parameters():
        param.requires_grad = False
        if param.ndim == 1:
            param.data = param.data.float()
    model.lm_head = CastOutputToFloat(model.lm_head)
    model.generation_config.max_length = None
    return model


def load_tokenizer(settings, revision, padding_side):
    tokenizer = AutoTokenizer.from_pretrained(
        settings["base_model"],
        revision=revision,
        padding_side=padding_side,
        use_fast=False,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.bos_token
    return tokenizer


def save_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def latest_checkpoint(output):
    required = (
        "adapter_config.json",
        "adapter_model.safetensors",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "trainer_state.json",
    )
    checkpoints = sorted(
        (p for p in output.glob("checkpoint-*") if p.name[11:].isdigit()),
        key=lambda p: int(p.name[11:]),
        reverse=True,
    )
    for path in checkpoints:
        if not all((path / name).is_file() for name in required):
            continue
        try:
            state = json.loads(
                (path / "trainer_state.json").read_text(encoding="utf-8")
            )
        except json.JSONDecodeError:
            continue
        if state["global_step"] == int(path.name[11:]):
            return str(path), state["global_step"]
    return None, 0


def train_adapter(resolved, output, data, log):
    settings = resolved["settings"]
    seed = resolved["seed"]
    set_seed(seed)
    revision = resolved["base_revision"]
    model = load_base(settings, revision)
    model = get_peft_model(model, adapter_config(resolved["model"]), revision=revision)
    trainable, total = model.get_nb_trainable_parameters()
    log(f"Trainable parameters: {trainable:,} / {total:,}")

    left_tokenizer = load_tokenizer(settings, revision, "left")
    right_tokenizer = load_tokenizer(settings, revision, "right")
    data_collator = make_data_collator(
        left_tokenizer,
        right_tokenizer,
        token_length_map[DATASET],
        gen_max_new_token_map[DATASET],
    )
    checkpoint, step = latest_checkpoint(output)
    log(f"Resuming from {checkpoint}" if checkpoint else "Starting training")
    log_path = output / "metrics.jsonl"
    trim_metrics(log_path, step)
    trainer = Trainer(
        model=model,
        train_dataset=data["train"],
        eval_dataset=data["valid"],
        data_collator=data_collator,
        callbacks=[LogMetrics(log_path, log)],
        args=TrainingArguments(
            output_dir=str(output),
            seed=seed,
            data_seed=seed,
            use_cpu=settings["device"] == "cpu",
            bf16=settings["dtype"] == "bfloat16",
            tf32=settings["tf32"] and settings["device"] == "cuda",
            num_train_epochs=settings["epochs"],
            per_device_train_batch_size=settings["batch_size"],
            per_device_eval_batch_size=settings["eval_batch_size"],
            gradient_accumulation_steps=settings["gradient_accumulation_steps"],
            gradient_checkpointing=settings["gradient_checkpointing"],
            learning_rate=settings["learning_rate"],
            warmup_steps=settings["warmup_steps"],
            weight_decay=settings["weight_decay"],
            max_grad_norm=settings["max_grad_norm"],
            lr_scheduler_type=settings["lr_scheduler_type"],
            torch_compile=settings["compile"],
            torch_compile_mode=settings["compile_mode"]
            if settings["compile"]
            else None,
            eval_strategy="steps",
            eval_steps=settings["eval_steps"],
            prediction_loss_only=True,
            save_strategy="steps",
            save_steps=settings["eval_steps"],
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            logging_steps=settings["logging_steps"],
            remove_unused_columns=False,
            report_to="none",
        ),
    )
    if trainer.args.device.type != settings["device"] or trainer.args.world_size != 1:
        raise ValueError("Trainer must use the requested device in a single process")
    trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model(str(output / "adapter"))
    trainer.save_state()
    training = {
        "trainable_parameters": trainable,
        "total_parameters": total,
        "best_validation_loss": trainer.state.best_metric,
        "best_step": trainer.state.best_global_step,
        "model_revision": revision,
    }
    save_json(output / "training.json", training)
    return model, left_tokenizer, training


def evaluate_set(model, tokenizer, dataset, name, settings, path):
    targets = [target.strip().lower().split()[-1] for target in dataset.targets]
    answers = "|".join(re.escape(target) for target in sorted(set(targets)))
    pattern = re.compile(rf"\b(?:{answers})\b", re.IGNORECASE)
    max_new_tokens = gen_max_new_token_map[name]
    collator = make_data_collator(
        tokenizer, tokenizer, token_length_map[name], max_new_tokens
    )
    loader = DataLoader(
        dataset, batch_size=settings["generation_batch_size"], collate_fn=collator
    )
    device = settings["device"]
    temporary = path.with_suffix(".jsonl.tmp")
    correct = offset = 0
    with (
        temporary.open("w", encoding="utf-8") as file,
        torch.inference_mode(),
        torch.autocast(
            device, dtype=torch.bfloat16, enabled=settings["dtype"] == "bfloat16"
        ),
    ):
        for batch in tqdm(loader, desc=name):
            batch = batch.to(device)
            generated = model.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                do_sample=False,
                num_beams=settings["generation_beams"],
                use_cache=True,
            )
            new_tokens = generated[:, batch["input_ids"].shape[1] :]
            texts = tokenizer.batch_decode(
                new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            for text in texts:
                match = pattern.search(text)
                prediction = match[0].lower() if match else None
                is_correct = prediction == targets[offset]
                row = {
                    "index": offset,
                    "input": dataset.inputs[offset],
                    "target": dataset.targets[offset],
                    "generation": text,
                    "prediction": prediction,
                    "answer": targets[offset],
                    "correct": is_correct,
                }
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                correct += is_correct
                offset += 1
    if offset != len(dataset):
        raise RuntimeError(
            f"{name}: generated {offset} answers for {len(dataset)} examples"
        )
    temporary.replace(path)
    return {"accuracy": correct / offset, "correct": correct, "total": offset}


def run_trial(resolved, data, output, resume, evaluate):
    settings = resolved["settings"]
    config_path = output / "config.yaml"
    metrics_path = output / "metrics.json"
    training_path = output / "training.json"
    if config_path.exists():
        if not resume:
            raise FileExistsError(f"{output} exists; use a new --run-id or --resume")
        saved = read_yaml(config_path)
        saved_files = saved["data"]
        files = resolved["data"]
        if (
            {k: v for k, v in saved.items() if k != "environment"}
            != {**resolved, "data": saved_files}
            or not {"train", "valid"} <= saved_files.keys()
            or any(
                saved_files[name] != files[name]
                for name in saved_files.keys() & files.keys()
            )
        ):
            raise ValueError(
                f"{output}: saved configuration differs; use a new --run-id"
            )
        if files.keys() - saved_files.keys():
            atomic_yaml(config_path, {**saved, "data": saved_files | files})
    else:
        output.mkdir(parents=True, exist_ok=False)
        env = environment(settings["device"])
        env.update({p: version(p) for p in ("transformers", "peft", "accelerate")})
        atomic_yaml(config_path, {**resolved, "environment": env})

    if evaluate and metrics_path.exists():
        tqdm.write(f"Skipping completed {output}")
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    if not evaluate and training_path.exists():
        tqdm.write(f"Skipping completed training in {output}")
        return json.loads(training_path.read_text(encoding="utf-8"))

    with (output / "train.log").open("a", encoding="utf-8", buffering=1) as file:

        def log(message, console=True):
            if console:
                tqdm.write(message)
            file.write(time.strftime("%Y-%m-%d %H:%M:%S ") + message + "\n")

        try:
            log(f"{resolved['model_id']}, seed={resolved['seed']}")
            if training_path.exists():
                training = json.loads(training_path.read_text(encoding="utf-8"))
                revision = training["model_revision"]
                tokenizer = load_tokenizer(settings, revision, "left")
                model = PeftModel.from_pretrained(
                    load_base(settings, revision),
                    output / "adapter",
                    torch_device="cpu",
                )
            else:
                model, tokenizer, training = train_adapter(resolved, output, data, log)
            if not evaluate:
                log(f"Best validation loss: {training['best_validation_loss']}")
                return training
            model.to(settings["device"]).eval()
            eval_dir = output / "eval"
            eval_dir.mkdir(exist_ok=True)
            scores = {}
            for name in EVAL_SETS:
                path = eval_dir / f"{name}.json"
                generations = path.with_suffix(".jsonl")
                if path.exists() and generations.exists():
                    scores[name] = json.loads(path.read_text(encoding="utf-8"))
                else:
                    scores[name] = evaluate_set(
                        model, tokenizer, data[name], name, settings, generations
                    )
                    save_json(path, scores[name])
                log(f"{name}: {scores[name]['accuracy']:.2%}")
            metrics = {
                **training,
                "eval_sets": scores,
                "macro_accuracy": statistics.mean(
                    row["accuracy"] for row in scores.values()
                ),
            }
            save_json(metrics_path, metrics)
            log(f"Macro accuracy: {metrics['macro_accuracy']:.2%}")
            return metrics
        except BaseException:
            log(traceback.format_exc(), console=False)
            raise


def load_data(data_dir, ratio, evaluate):
    data, files = {}, {}
    common_dir = Path(dataset_map[DATASET])
    splits = [("train", "train"), ("valid", "valid")]
    if evaluate:
        splits.extend((name, "test") for name in EVAL_SETS)
    for name, split in splits:
        key = DATASET if split != "test" else name
        folder = data_dir / Path(dataset_map[key]).relative_to(common_dir)
        path = folder / f"{split}.json"
        dataset = CSDataset(
            folder,
            split,
            task_map[key],
            training_ratio=ratio if split == "train" else 1.0,
        )
        if not len(dataset):
            raise ValueError(f"Empty dataset: {path}")
        data[name] = dataset
        stat = path.stat()
        files[name] = {
            "path": str(path),
            "examples": len(dataset),
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    return data, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--configs", nargs="+", type=Path)
    parser.add_argument(
        "--settings", type=Path, help="YAML overrides for shared training defaults"
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[74])
    parser.add_argument("--runs-dir", type=Path, default=WORKSPACE / "runs")
    parser.add_argument("--data-dir", type=Path, default=Path(dataset_map[DATASET]))
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--eval",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Evaluate on the eight test datasets after training (enabled by default)",
    )
    for key, default in DEFAULTS.items():
        options = (
            {"action": argparse.BooleanOptionalAction}
            if isinstance(default, bool)
            else {"type": type(default)}
        )
        parser.add_argument(
            "--" + key.replace("_", "-"), default=argparse.SUPPRESS, **options
        )
    args = parser.parse_args()
    if (
        not args.run_id
        or args.run_id in {".", ".."}
        or any(c in args.run_id for c in "/\\:")
    ):
        parser.error("--run-id must be a single directory name")
    if len(set(args.seeds)) != len(args.seeds) or any(
        not 0 <= seed < 2**32 for seed in args.seeds
    ):
        parser.error("Seeds must be distinct integers in [0, 2**32)")

    settings = DEFAULTS.copy()
    if args.settings:
        overrides = read_yaml(args.settings)
        if overrides.keys() - DEFAULTS.keys():
            parser.error(
                f"Unknown settings: {sorted(overrides.keys() - DEFAULTS.keys())}"
            )
        settings.update(overrides)
    settings.update(
        {key: value for key, value in vars(args).items() if key in DEFAULTS}
    )
    if settings["device"] not in {"cuda", "xpu", "cpu"} or settings["dtype"] not in {
        "float32",
        "bfloat16",
    }:
        parser.error("Use cuda, xpu or cpu with bfloat16 or float32")
    if (
        settings["device"] != "cpu"
        and not getattr(torch, settings["device"]).is_available()
    ):
        parser.error(f"Requested device {settings['device']} is unavailable")
    if (
        not 0 < settings["training_ratio"] <= 1
        or not math.isfinite(settings["learning_rate"])
        or settings["learning_rate"] <= 0
    ):
        parser.error(
            "Require a training ratio in (0, 1] and a positive finite learning rate"
        )
    if any(
        settings[key] < 1
        for key in (
            "epochs",
            "batch_size",
            "eval_batch_size",
            "generation_batch_size",
            "generation_beams",
            "gradient_accumulation_steps",
            "eval_steps",
            "logging_steps",
        )
    ):
        parser.error("Epoch, batch, beam and step counts must be positive")

    paths = args.configs or sorted(CONFIG_DIR.glob("*.yaml"))
    if not paths or len({p.stem for p in paths}) != len(paths):
        parser.error("Provide adapter configs with unique file stems")
    configs = {p.stem: read_yaml(p) for p in paths}
    for config in configs.values():
        adapter_config(config)

    data, files = load_data(
        args.data_dir.resolve(), settings["training_ratio"], args.eval
    )
    revision = resolve_revision(settings["base_model"], settings["revision"] or None)
    base_revision = getattr(revision, "resolved", revision)
    if settings["device"] == "cuda":
        enable_tf32(settings["tf32"])
    results = {name: [] for name in configs}
    for seed in args.seeds:
        for name, config in configs.items():
            resolved = {
                "run_id": args.run_id,
                "seed": seed,
                "model_id": name,
                "base_revision": base_revision,
                "settings": settings,
                "target_modules": TARGET_MODULES,
                "model": config,
                "data": files,
            }
            output = args.runs_dir.resolve() / args.run_id / f"seed_{seed}" / name
            results[name].append(
                run_trial(resolved, data, output, args.resume, args.eval)
            )
            gc.collect()
            if settings["device"] != "cpu":
                getattr(torch, settings["device"]).empty_cache()

    if not args.eval:
        return

    print(f"\n{'Config':<16} {'Parameters':>12}  Macro accuracy")
    for name, trials in results.items():
        values = [row["macro_accuracy"] for row in trials]
        spread = f" ± {statistics.stdev(values):.2%}" if len(values) > 1 else ""
        print(
            f"{name:<16} {trials[0]['trainable_parameters']:>12,}  {statistics.mean(values):.2%}{spread}"
        )


if __name__ == "__main__":
    main()
