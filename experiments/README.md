# Survey experiments

This directory contains the code and configurations for the survey's efficiency benchmarking and pre-training experiments on GPT-2 and PEFT experiments on Llama-3.2-1B.

## Project structure

```text
experiments/
├── README.md
├── data/
│   ├── commonsense/           # PEFT data sources and split preparation
│   └── fineweb/               # FineWeb-Edu tokenization and split preparation
└── tensors/
    ├── configs/
    │   ├── train_configs/     # Dense and tensorized GPT-2 configurations
    │   └── peft_configs/      # LoRA, Kronecker, TT, and TTM adapters configurations
    ├── experiments/
    │   ├── exp_train.py       # Pre-training experiment
    │   ├── exp_efficiency.py  # Efficiency experiment
    │   └── exp_peft.py        # PEFT experiment
    ├── src/tensors/           # Tensor layers, adapters, GPT-2, and data utils
    ├── tests/                 # Tests for the tensor library
    ├── pyproject.toml         # Python project configuration
    └── uv.lock                # Locked dependencies
```

## Set up the environment

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). From the repository root, run the commands below, choosing one extra for your hardware.

```sh
cd experiments/tensors
uv python install 3.12
uv sync --frozen --extra cuda
```

`--frozen` ensures that the versions of packages specified in our lockfile are installed.

## Data

This table specifies the data sources and instructions for the data preparation.

| Experiment | Data | Instructions |
|---|---|---|
| Pre-training | [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), subset `sample-10BT` | [FineWeb-Edu instruction](data/fineweb/README.md) |
| PEFT | [Commonsense170K](https://github.com/AGI-Edgerunners/LLM-Adapters/blob/816657208af4db747803f87ba40a4c71383fed7a/ft-training_set/commonsense_170k.json) and [LLM-Adapters evaluation sets](https://github.com/AGI-Edgerunners/LLM-Adapters/tree/816657208af4db747803f87ba40a4c71383fed7a/dataset) | [Commonsense instruction](data/commonsense/README.md) |


## Run the experiments

Once the environment is set up and the data is prepared, run the following commands in `experiments/tensors/` to reproduce the experiments from the paper.

### Efficiency benchmark

```sh
uv run --no-sync python experiments/exp_efficiency.py --run-id exp_efficiency --seeds 0
```

### Pre-training

```sh
uv run --no-sync python experiments/exp_train.py --run-id exp_train --seeds 0 1 2
```

### Parameter-efficient fine-tuning

```sh
uv run --no-sync python experiments/exp_peft.py --run-id exp_peft --seeds 0 1 2
```

Evaluation on the eight benchmarks is enabled by default. Add `--no-eval` to run only training and validation on Commonsense170K.

## Outputs

By default, each script writes resolved settings and results under `experiments/runs/<run-id>/seed_<seed>/<config>/` relative to the repository root.
