"""Train models from configs/train_configs/*.yaml sequentially.

Examples:
    python experiments/exp_train.py --run-id exp_train --seeds 0 1
    python experiments/exp_train.py --run-id ttm_96 --configs configs/train_configs/ttm_96.yaml

Outputs: runs/<run-id>/seed_<seed>/<config>/.
"""

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.backends.opt_einsum
import yaml
from tqdm import tqdm

from tensors.gpt import GPT, GPTConfig
from tensors.tensor_layers import TensorLinearConfig

print(f"opt_einsum enabled?: {torch.backends.opt_einsum.enabled}")

REPO = Path(__file__).resolve().parents[1]
TRAIN_CONFIG_DIR = REPO / "configs" / "train_configs"
WORKSPACE = REPO.parent.parent if REPO.parent.name == "worktrees" else REPO.parent
DEFAULTS = {
    "dataset": "fineweb",
    "batch_size": 32,
    "gradient_accumulation_steps": 16,  # gradient_accumulation_steps * batch_size = 512
    "block_size": 1024,
    "n_layer": 12,
    "n_head": 12,
    "n_embd": 768,
    "vocab_size": 50304,
    "dropout": 0.0,
    "bias": False,
    "bias_ten": False,
    "learning_rate": 6e-4,
    "max_iters": 4768,  # ~ 2.5B tokens (a little less)
    "weight_decay": 0.1,
    "beta1": 0.9,
    "beta2": 0.95,
    "eps": 1e-8,
    "grad_clip": 1.0,
    "decay_lr": True,
    "warmup_iters": 235,  # ~ 5% of max_iters
    "lr_decay_iters": 4768,
    "min_lr": 6e-5,
    "eval_interval": 100,
    "eval_iters": 10,
    "log_interval": 1,
    "checkpoint_interval": 100,
    "device": "cuda",
    "dtype": "bfloat16",
    "compile": True,
    "allow_tf32": True,
}
PROJECTIONS = ("attn_qkv", "attn_proj", "mlp_fc", "mlp_proj")


def read_yaml(path):
    with Path(path).open(encoding="utf-8") as file:
        result = yaml.safe_load(file)
    if not isinstance(result, dict):
        raise TypeError(f"{path}: expected a YAML mapping")
    return result


def atomic_yaml(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    temporary.replace(path)


def model_args(config, settings):
    unknown = config.keys() - {"name", "R", *PROJECTIONS}
    if unknown:
        raise ValueError(f"Unknown model keys: {sorted(unknown)}")
    name = config.get("name")
    if name not in {"dense", "kron", "tt", "ttm"}:
        raise ValueError(f"Unknown model name: {name!r}")
    result = {
        key: settings[key]
        for key in (
            "n_layer",
            "n_head",
            "n_embd",
            "block_size",
            "vocab_size",
            "dropout",
            "bias",
        )
    }
    width = settings["n_embd"]
    shapes = (
        (width, 3 * width),
        (width, width),
        (width, 4 * width),
        (4 * width, width),
    )
    if name != "dense":
        for projection, shape in zip(PROJECTIONS, shapes, strict=True):
            modes = config[projection]
            if (
                not isinstance(modes, list)
                or len(modes) != 2
                or any(not isinstance(side, list) or not side for side in modes)
                or any(type(n) is not int or n <= 0 for side in modes for n in side)
                or tuple(math.prod(side) for side in modes) != shape
            ):
                raise ValueError(f"{projection}: modes {modes!r} must match {shape}")
            result[projection] = TensorLinearConfig(
                name, *modes, config["R"], bias=settings["bias_ten"]
            )
    return result


def validate_settings(settings):
    for key in (
        "batch_size",
        "gradient_accumulation_steps",
        "block_size",
        "n_layer",
        "n_head",
        "n_embd",
        "vocab_size",
        "max_iters",
        "eval_interval",
        "eval_iters",
        "log_interval",
        "checkpoint_interval",
        "lr_decay_iters",
    ):
        if type(settings[key]) is not int or settings[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if settings["n_embd"] % settings["n_head"]:
        raise ValueError("n_embd must be divisible by n_head")
    if not 0 <= settings["warmup_iters"] < settings["lr_decay_iters"]:
        raise ValueError("Require 0 <= warmup_iters < lr_decay_iters")
    if not 0 <= settings["dropout"] < 1:
        raise ValueError("Require 0 <= dropout < 1")
    if not 0 <= settings["min_lr"] <= settings["learning_rate"]:
        raise ValueError("Require 0 <= min_lr <= learning_rate")
    if (
        settings["weight_decay"] < 0
        or settings["grad_clip"] < 0
        or settings["eps"] <= 0
    ):
        raise ValueError("Invalid weight_decay, grad_clip, or eps")
    if any(not 0 <= settings[key] < 1 for key in ("beta1", "beta2")):
        raise ValueError("AdamW beta values must be in [0, 1)")
    if settings["dtype"] not in {"float32", "float16", "bfloat16"}:
        raise ValueError("dtype must be float32, float16, or bfloat16")
    if torch.device(settings["device"]).type not in {"cpu", "cuda", "xpu"}:
        raise ValueError("device must be cpu, cuda, or xpu")


class Batches:
    def __init__(self, data, settings, seed):
        self.data = data
        self.batch_size = settings["batch_size"]
        self.block_size = settings["block_size"]
        self.device = settings["device"]
        self.train_pos = 0
        self.epochs = 0
        self.eval_rng = torch.Generator().manual_seed(seed)

    def get(self, split, sequential=False):
        data = self.data[split]
        if sequential:
            end = min(self.train_pos + self.batch_size * self.block_size, len(data) - 1)
            ix = torch.arange(self.train_pos, end, self.block_size)
            ix = ix.clamp(max=len(data) - self.block_size - 1)
            self.train_pos = end
            if end == len(data) - 1:
                self.train_pos = 0
                self.epochs += 1
        else:
            ix = torch.randint(
                len(data) - self.block_size, (self.batch_size,), generator=self.eval_rng
            )
        x = torch.from_numpy(
            np.stack([data[i : i + self.block_size] for i in ix.tolist()]).astype(
                np.int64
            )
        )
        y = torch.from_numpy(
            np.stack(
                [data[i + 1 : i + 1 + self.block_size] for i in ix.tolist()]
            ).astype(np.int64)
        )
        return x.to(self.device), y.to(self.device)


def get_lr(step, settings):
    lr = settings["learning_rate"]
    if not settings["decay_lr"]:
        return lr
    if step < settings["warmup_iters"]:
        return lr * (step + 1) / (settings["warmup_iters"] + 1)
    if step >= settings["lr_decay_iters"]:
        return settings["min_lr"]
    ratio = (step - settings["warmup_iters"]) / (
        settings["lr_decay_iters"] - settings["warmup_iters"]
    )
    return settings["min_lr"] + 0.5 * (1 + math.cos(math.pi * ratio)) * (
        lr - settings["min_lr"]
    )


def environment(device):
    def git(*args):
        result = subprocess.run(
            ["git", "-c", f"safe.directory={REPO.as_posix()}", "-C", str(REPO), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else "unknown"

    device_type = torch.device(device).type
    accelerator = getattr(torch, device_type) if device_type != "cpu" else None
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_status": git("status", "--short"),
        "python": platform.python_version(),
        "pytorch": str(torch.__version__),
        "numpy": np.__version__,
        "pyyaml": yaml.__version__,
        "platform": platform.platform(),
        "device_name": accelerator.get_device_name(device)
        if accelerator
        else platform.processor(),
        "cuda_version": torch.version.cuda,
    }


def trim_metrics(path, step):
    """Remove records after the last committed checkpoint before replaying steps."""
    if not path.exists():
        return
    lines = path.read_text(encoding="utf-8").splitlines()
    kept = []
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1:
                break  # A process kill may leave a partial final record.
            raise
        if row["iter"] <= step:
            kept.append(line)
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    temporary.replace(path)


def train_one(resolved, data, output, resume):
    settings = resolved["settings"]
    config_path = output / "config.yaml"
    checkpoint_path = output / "ckpt.pt"
    if config_path.exists():
        if not resume:
            raise FileExistsError(
                f"{output} exists; use another --run-id or enable --resume"
            )
        saved = read_yaml(config_path)
        if {k: v for k, v in saved.items() if k != "environment"} != resolved:
            raise ValueError(
                f"{output}: saved configuration differs; use a new --run-id"
            )
    elif checkpoint_path.exists():
        raise ValueError(f"{output}: checkpoint exists without config.yaml")
    output.mkdir(parents=True, exist_ok=True)
    if not config_path.exists():
        atomic_yaml(
            config_path, {**resolved, "environment": environment(settings["device"])}
        )

    checkpoint = (
        torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint_path.exists()
        else None
    )
    if checkpoint is not None and checkpoint["completed"]:
        tqdm.write(f"Skipping completed {output}")
        return
    step = checkpoint["iter_num"] if checkpoint else 0
    trim_metrics(output / "metrics.jsonl", step)
    with (output / "train.log").open("a", encoding="utf-8", buffering=1) as log_file:

        def log(message, console=True):
            if console:
                tqdm.write(message)
            log_file.write(time.strftime("%Y-%m-%d %H:%M:%S ") + message + "\n")

        try:
            log(
                f"{'Resuming' if checkpoint else 'Starting'} {output.name}, seed={resolved['seed']}, iter={step}"
            )
            train_loop(resolved, data, output, checkpoint, log)
        except BaseException:
            log_file.write(traceback.format_exc())
            log_file.flush()
            raise


def train_loop(resolved, data, output, checkpoint, log):
    settings = resolved["settings"]
    seed = resolved["seed"]
    torch.manual_seed(seed)
    device_type = torch.device(settings["device"]).type
    accelerator = getattr(torch, device_type) if device_type != "cpu" else None
    torch.backends.cuda.matmul.allow_tf32 = settings["allow_tf32"]
    torch.backends.cudnn.allow_tf32 = settings["allow_tf32"]
    args = model_args(resolved["model"], settings)
    raw_model = GPT(GPTConfig(**args)).to(settings["device"])
    optimizer = raw_model.configure_optimizers(
        settings["weight_decay"],
        settings["learning_rate"],
        (settings["beta1"], settings["beta2"]),
        device_type,
    )
    for group in optimizer.param_groups:
        group["eps"] = settings["eps"]
    scaler = torch.amp.GradScaler(
        device_type, enabled=device_type != "cpu" and settings["dtype"] == "float16"
    )
    batches = Batches(data, settings, seed)
    step, best_val_loss, tokens_seen = 0, float("inf"), 0
    if checkpoint:
        raw_model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        step = checkpoint["iter_num"]
        best_val_loss = checkpoint["best_val_loss"]
        tokens_seen = checkpoint["tokens_seen"]
        batches.train_pos = checkpoint["train_pos"]
        batches.epochs = checkpoint["epochs"]
        batches.eval_rng.set_state(checkpoint["eval_rng"])
    model = torch.compile(raw_model) if settings["compile"] else raw_model
    if checkpoint:
        torch.set_rng_state(checkpoint["torch_rng"])
        if accelerator:
            accelerator.set_rng_state_all(checkpoint["device_rng"])
    del checkpoint
    log(
        f"Parameters={sum(p.numel() for p in raw_model.parameters()):,}; "
        f"tokens/iter <= {settings['batch_size'] * settings['block_size'] * settings['gradient_accumulation_steps']:,}"
    )

    def autocast():
        if device_type == "cpu" or settings["dtype"] == "float32":
            return nullcontext()
        return torch.amp.autocast(device_type, dtype=getattr(torch, settings["dtype"]))

    def save(completed=False):
        state = {
            "model": raw_model.state_dict(),
            "model_args": asdict(raw_model.config),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "iter_num": step,
            "best_val_loss": best_val_loss,
            "train_pos": batches.train_pos,
            "epochs": batches.epochs,
            "tokens_seen": tokens_seen,
            "eval_rng": batches.eval_rng.get_state(),
            "torch_rng": torch.get_rng_state(),
            "device_rng": accelerator.get_rng_state_all() if accelerator else None,
            "completed": completed,
        }
        temporary = output / "ckpt.pt.tmp"
        torch.save(state, temporary)
        temporary.replace(output / "ckpt.pt")

    with (output / "metrics.jsonl").open("a", encoding="utf-8", buffering=1) as metrics:

        def record(event, **values):
            metrics.write(json.dumps({"event": event, "iter": step, **values}) + "\n")

        @torch.no_grad()
        def evaluate():
            nonlocal best_val_loss
            model.eval()
            losses = {}
            for split in ("train", "val"):
                total = 0.0
                for _ in range(settings["eval_iters"]):
                    x, y = batches.get(split)
                    with autocast():
                        _, loss = model(x, y)
                    total += loss.item()
                losses[split] = total / settings["eval_iters"]
            best_val_loss = min(best_val_loss, losses["val"])
            log(
                f"step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}"
            )
            record("eval", train_loss=losses["train"], val_loss=losses["val"])
            model.train()

        if step == 0 and not (output / "ckpt.pt").exists():
            evaluate()
            save()
        with tqdm(
            total=settings["max_iters"], initial=step, desc=output.name, unit="iter"
        ) as progress:
            while step < settings["max_iters"]:
                started = time.perf_counter()
                lr = get_lr(step, settings)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                total_loss = 0.0
                for _ in range(settings["gradient_accumulation_steps"]):
                    x, y = batches.get("train", sequential=True)
                    with autocast():
                        _, loss = model(x, y)
                        scaled_loss = loss / settings["gradient_accumulation_steps"]
                    scaler.scale(scaled_loss).backward()
                    total_loss += loss.detach().item()
                    tokens_seen += x.numel()
                if settings["grad_clip"]:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        raw_model.parameters(), settings["grad_clip"]
                    )
                scaler.step(optimizer)
                scaler.update()
                if accelerator:
                    accelerator.synchronize()
                elapsed = time.perf_counter() - started
                step += 1
                loss_value = total_loss / settings["gradient_accumulation_steps"]
                if step % settings["log_interval"] == 0:
                    record(
                        "train",
                        loss=loss_value,
                        lr=lr,
                        seconds=elapsed,
                        completed_epochs=batches.epochs,
                        tokens_seen=tokens_seen,
                    )
                    log(
                        f"iter {step}: loss {loss_value:.4f}, lr {lr:.6g}, time {elapsed:.3f}s",
                        console=False,
                    )
                    progress.set_postfix(
                        loss=f"{loss_value:.4f}",
                        epoch=batches.epochs + 1,
                        refresh=False,
                    )
                progress.update(1)
                if (
                    step % settings["eval_interval"] == 0
                    or step == settings["max_iters"]
                ):
                    evaluate()
                if (
                    step % settings["checkpoint_interval"] == 0
                    or step == settings["max_iters"]
                ):
                    save(completed=step == settings["max_iters"])
                    log(f"Saved checkpoint at iter {step}")
        log("Training completed")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--configs", nargs="+", type=Path)
    parser.add_argument(
        "--settings", type=Path, help="YAML overrides for shared training defaults"
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1337])
    parser.add_argument("--runs-dir", type=Path, default=WORKSPACE / "runs")
    parser.add_argument(
        "--data-dir", type=Path, help="Folder containing train.npy and val.npy"
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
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
        or any(c in args.run_id for c in "/\\")
    ):
        parser.error("--run-id must be a single directory name")
    if any(seed < 0 or seed >= 2**63 for seed in args.seeds) or len(
        set(args.seeds)
    ) != len(args.seeds):
        parser.error("Seeds must be distinct integers in [0, 2**63)")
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
    validate_settings(settings)
    config_paths = args.configs or sorted(TRAIN_CONFIG_DIR.glob("*.yaml"))
    if not config_paths or len({path.stem for path in config_paths}) != len(
        config_paths
    ):
        parser.error("Provide model configs with unique file stems")
    configs = [(path.stem, read_yaml(path)) for path in config_paths]
    for _, config in configs:
        model_args(config, settings)  # Validate every model before starting the sweep.
    data_dir = (
        args.data_dir
        or Path(os.environ.get("TENSOR_DATA_DIR", WORKSPACE / "data"))
        / settings["dataset"]
    ).resolve()
    data, files = {}, {}
    for split in ("train", "val"):
        path = data_dir / f"{split}.npy"
        data[split] = np.load(path, mmap_mode="r")
        if (
            data[split].ndim != 1
            or len(data[split]) <= settings["block_size"]
            or data[split].dtype.kind not in "iu"
        ):
            raise ValueError(
                f"{path}: expected a 1D integer array longer than block_size"
            )
        files[split] = {
            "path": str(path),
            "tokens": len(data[split]),
            "dtype": str(data[split].dtype),
            "bytes": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
        }
    for seed in args.seeds:
        for model_id, config in configs:
            resolved = {
                "run_id": args.run_id,
                "seed": seed,
                "model_id": model_id,
                "settings": settings,
                "model": config,
                "data": files,
                "model_args": asdict(GPTConfig(**model_args(config, settings))),
            }
            output = args.runs_dir.resolve() / args.run_id / f"seed_{seed}" / model_id
            train_one(resolved, data, output, args.resume)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(
            "Interrupted. Repeat the command to resume from the latest checkpoint.",
            file=sys.stderr,
        )
        raise SystemExit(130) from None
