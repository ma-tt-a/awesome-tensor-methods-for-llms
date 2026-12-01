"""Compare eager and compiled GPT-2 forward + backward on synthetic token batches.

Examples:
    python experiments/efficiency.py --run-id exp_efficiency
    python experiments/efficiency.py --run-id ttm_96 --configs configs/train_configs/ttm_96.yaml

Outputs: runs/<run-id>/seed_<seed>/<config>/.
"""

import argparse
import json
import multiprocessing as mp
import random
import statistics
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from dataclasses import asdict
from pathlib import Path

import torch
import torch.backends.opt_einsum

print(f"opt_einsum enabled?: {torch.backends.opt_einsum.enabled}")


from exp_train import (
    DEFAULTS as TRAIN_DEFAULTS,
)
from exp_train import (
    TRAIN_CONFIG_DIR,
    WORKSPACE,
    atomic_yaml,
    environment,
    model_args,
    read_yaml,
)
from torch.utils.flop_counter import FlopCounterMode

from tensors.gpt import GPT, GPTConfig

DEFAULTS = {
    **{
        key: TRAIN_DEFAULTS[key]
        for key in (
            "n_layer",
            "n_head",
            "n_embd",
            "vocab_size",
            "dropout",
            "bias",
            "bias_ten",
        )
    },
    "device": "cuda",
    "dtype": "bfloat16",
    "block_size": 512,
    "batch_sizes": [1, 4, 8, 16, 32, 48, 64, 96],
    "n": 11,
    "K": 25,
    "warmup": 5,
    "compile_mode": "reduce-overhead",
    "fullgraph": True,
    "allow_tf32": True,
    "count_flops": True,
    "order_seed": 0,
}


def validate_settings(settings):
    for key in (
        "n_layer",
        "n_head",
        "n_embd",
        "vocab_size",
        "block_size",
        "n",
        "K",
        "warmup",
    ):
        if type(settings[key]) is not int or settings[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    batches = settings["batch_sizes"]
    if (
        not isinstance(batches, list)
        or not batches
        or any(type(batch) is not int or batch <= 0 for batch in batches)
        or len(set(batches)) != len(batches)
    ):
        raise ValueError("batch_sizes must be distinct positive integers")
    if settings["n_embd"] % settings["n_head"]:
        raise ValueError("n_embd must be divisible by n_head")
    if not 0 <= settings["dropout"] < 1:
        raise ValueError("Require 0 <= dropout < 1")
    if settings["dtype"] not in {"float32", "float16", "bfloat16"}:
        raise ValueError("dtype must be float32, float16, or bfloat16")
    if torch.device(settings["device"]).type not in {"cpu", "cuda", "xpu"}:
        raise ValueError("device must be cpu, cuda, or xpu")
    if settings["compile_mode"] not in {
        "default",
        "reduce-overhead",
        "max-autotune",
        "max-autotune-no-cudagraphs",
    }:
        raise ValueError("Invalid compile_mode")
    for key in ("bias", "bias_ten", "fullgraph", "allow_tf32", "count_flops"):
        if type(settings[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if type(settings["order_seed"]) is not int:
        raise ValueError("order_seed must be an integer")


def fwd_bwd(model, inputs, dtype):
    model.zero_grad(set_to_none=True)
    context = (
        nullcontext()
        if dtype == "float32"
        else torch.amp.autocast(inputs[0].device.type, dtype=getattr(torch, dtype))
    )
    with context:
        _, loss = model(*inputs)
    loss.backward()
    return loss.detach()


def bench_one(resolved, mode, batch_size, output):
    """One fresh process per model/seed/batch/mode; no accelerator contention."""
    with (
        (output / "benchmark.log").open("a", encoding="utf-8", buffering=1) as log,
        redirect_stdout(log),
        redirect_stderr(log),
    ):
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {mode}, batch={batch_size}")
        try:
            return measure(resolved, mode, batch_size)
        except BaseException:
            traceback.print_exc()
            raise


def measure(resolved, mode, batch_size):
    settings = resolved["settings"]
    device = torch.device(settings["device"])
    accelerator = getattr(torch, device.type) if device.type != "cpu" else None
    if accelerator:
        accelerator.set_device(
            device.index if device.index is not None else accelerator.current_device()
        )
    torch.manual_seed(resolved["seed"])
    torch.backends.cuda.matmul.allow_tf32 = settings["allow_tf32"]
    torch.backends.cudnn.allow_tf32 = settings["allow_tf32"]
    raw_model = GPT(GPTConfig(**model_args(resolved["model"], settings))).to(device)
    raw_model.train()
    params = raw_model.get_num_params()
    params_total = sum(p.numel() for p in raw_model.parameters())
    inputs = tuple(
        torch.randint(
            settings["vocab_size"], (batch_size, settings["block_size"]), device=device
        )
        for _ in range(2)
    )
    flops = None
    model = raw_model
    if mode == "eager" and settings["count_flops"]:
        with FlopCounterMode(display=False) as counter:
            fwd_bwd(model, inputs, settings["dtype"])
        flops = counter.get_total_flops()
    elif mode == "compiled":
        torch._dynamo.config.error_on_recompile = True
        model = torch.compile(
            model,
            fullgraph=settings["fullgraph"],
            dynamic=False,
            mode=settings["compile_mode"],
        )
    torch.manual_seed(resolved["seed"])
    for _ in range(settings["warmup"]):
        loss = fwd_bwd(model, inputs, settings["dtype"])
    if not torch.isfinite(loss).item():
        raise RuntimeError("Non-finite warmup loss")
    model.zero_grad(set_to_none=True)
    if accelerator:
        accelerator.synchronize(device)
        accelerator.reset_peak_memory_stats(device)

    medians = []
    for trial in range(settings["n"]):
        torch.manual_seed((resolved["seed"] + 1000 + trial) % 2**63)
        times = []
        for _ in range(settings["K"]):
            if accelerator:
                accelerator.synchronize(device)
                start = accelerator.Event(enable_timing=True)
                end = accelerator.Event(enable_timing=True)
                start.record()
                fwd_bwd(model, inputs, settings["dtype"])
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end))
            else:
                started = time.perf_counter()
                fwd_bwd(model, inputs, settings["dtype"])
                times.append((time.perf_counter() - started) * 1000)
        medians.append(statistics.median(times))
    median_ms = statistics.median(medians)
    return {
        "comp_mode": mode,
        "batch_size": batch_size,
        "seq_len": settings["block_size"],
        "medians_ms": medians,
        "median_ms": median_ms,
        "tokens_per_second": batch_size * settings["block_size"] * 1000 / median_ms,
        "params": params,
        "params_total": params_total,
        "flops": flops,
        "peak_mem": accelerator.max_memory_allocated(device) if accelerator else None,
    }


def save_results(output, records):
    """Preserve each completed measurement and derive paired speedups."""
    for record in records:
        eager = next(
            (
                r
                for r in records
                if r["comp_mode"] == "eager" and r["batch_size"] == record["batch_size"]
            ),
            None,
        )
        if eager is not None:
            # Compiled FLOPs are the eager operation count, not a kernel measurement.
            record["flops"] = eager["flops"]
            record["speedup_vs_eager"] = eager["median_ms"] / record["median_ms"]
    temporary = output / "results.json.tmp"
    temporary.write_text(
        json.dumps({"results": records}, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(output / "results.json")


def prepare_output(output, resolved, resume):
    config_path = output / "config.yaml"
    if output.exists() and any(output.iterdir()):
        if not resume:
            raise FileExistsError(
                f"{output} exists; use another --run-id or enable --resume"
            )
        if not config_path.exists():
            raise ValueError(f"{output}: missing config.yaml")
        saved = read_yaml(config_path)
        if {k: v for k, v in saved.items() if k != "environment"} != resolved:
            raise ValueError(
                f"{output}: saved configuration differs; use a new --run-id"
            )
    output.mkdir(parents=True, exist_ok=True)
    if not config_path.exists():
        atomic_yaml(
            config_path,
            {**resolved, "environment": environment(resolved["settings"]["device"])},
        )
    path = output / "results.json"
    return (
        json.loads(path.read_text(encoding="utf-8"))["results"] if path.exists() else []
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--configs", nargs="+", type=Path)
    parser.add_argument(
        "--settings", type=Path, help="YAML overrides for benchmark defaults"
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--runs-dir", type=Path, default=WORKSPACE / "runs")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    for key, default in DEFAULTS.items():
        if isinstance(default, bool):
            options = {"action": argparse.BooleanOptionalAction}
        elif isinstance(default, list):
            options = {"nargs": "+", "type": int}
        else:
            options = {"type": type(default)}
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
    if len(set(args.seeds)) != len(args.seeds) or any(
        not 0 <= seed < 2**63 for seed in args.seeds
    ):
        parser.error("Seeds must be distinct integers in [0, 2**63)")
    settings = DEFAULTS.copy()
    if args.settings:
        overrides = read_yaml(args.settings)
        if overrides.keys() - DEFAULTS.keys():
            parser.error(
                f"Unknown settings: {sorted(overrides.keys() - DEFAULTS.keys())}"
            )
        settings.update(overrides)
    settings.update({k: v for k, v in vars(args).items() if k in DEFAULTS})
    validate_settings(settings)
    paths = args.configs or sorted(TRAIN_CONFIG_DIR.glob("*.yaml"))
    if not paths or len({path.stem for path in paths}) != len(paths):
        parser.error("Provide model configs with unique file stems")
    configs = [(path.stem, read_yaml(path)) for path in paths]
    for _, config in configs:
        model_args(config, settings)

    jobs, outputs = [], {}
    for seed in args.seeds:
        for model_id, config in configs:
            resolved = {
                "experiment": "efficiency",
                "run_id": args.run_id,
                "seed": seed,
                "model_id": model_id,
                "settings": settings,
                "model": config,
                "data": {"kind": "synthetic", "distribution": "uniform token IDs"},
                "model_args": asdict(GPTConfig(**model_args(config, settings))),
            }
            output = args.runs_dir.resolve() / args.run_id / f"seed_{seed}" / model_id
            records = prepare_output(output, resolved, args.resume)
            outputs[output] = records
            completed = {(r["comp_mode"], r["batch_size"]) for r in records}
            for mode in ("eager", "compiled"):
                for batch in settings["batch_sizes"]:
                    if (mode, batch) not in completed:
                        jobs.append((resolved, mode, batch, output))
    random.Random(settings["order_seed"]).shuffle(jobs)
    print(f"Pending measurements: {len(jobs)}", flush=True)
    if not jobs:
        return
    with ProcessPoolExecutor(
        max_workers=1, mp_context=mp.get_context("spawn"), max_tasks_per_child=1
    ) as executor:
        for index, job in enumerate(jobs, 1):
            resolved, mode, batch, output = job
            print(
                f"[{index}/{len(jobs)}] {resolved['model_id']}, seed={resolved['seed']}, "
                f"{mode}, batch={batch}",
                flush=True,
            )
            record = executor.submit(bench_one, *job).result()
            outputs[output].append(record)
            save_results(output, outputs[output])
            print(f"  {record['median_ms']:.2f} ms; results: {output}", flush=True)


if __name__ == "__main__":
    main()
