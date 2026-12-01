# Tensors

The Python package and experiment entry points live here. See the [survey experiments README](../README.md) for setup, datasets, and run commands.

## Project structure

```text
tensors/
├── README.md
├── .python-version                 # Python version used by uv
├── pyproject.toml                  # Project configuration
├── uv.lock                         # Locked dependencies
├── configs/
│   ├── train_configs/              # Dense and tensorized GPT-2 model configurations
│   └── peft_configs/               # LoRA, Kronecker, TT, and TTM adapter configurations
├── experiments/
│   ├── exp_train.py                # Pre-trains GPT-2 across configs and seeds
│   ├── exp_efficiency.py           # Compares eager and compiled forward/backward passes
│   ├── exp_peft.py                 # Trains and evaluates Llama-3.2 1B adapters
│   ├── train.py                    # Trains one GPT-2 configuration and samples text
│   ├── fine_tune.py                # Trains one tensor adapter on Llama-3.2-1B
│   └── evaluate.py                 # Evaluates a model on one commonsense benchmark
├── src/
│   └── tensors/
│       ├── __init__.py             # Package entry point
│       ├── gpt.py                  # Tensorized GPT-2 model
│       ├── tensor_algebra.py       # Kronecker, TT, and TTM contractions and reconstructions
│       ├── tensor_decompositions.py # Factorized matrix classess
│       ├── tensor_layers.py        # Tensorized linear layer and its configuration
│       ├── tensor_adapters.py      # Tensor adapters and integration with Hugging Face PEFT
│       ├── utils.py                # Factory for factorized matrices
│       └── data/
│           ├── __init__.py         # Data subpackage
│           ├── datasets.py         # Commonsense loader, dataset, and data collator
│           └── utils.py            # Dataset paths, prompt tokenization and formatting
└── tests/                          # Tests for tensor operations, layers, and adapters
```
