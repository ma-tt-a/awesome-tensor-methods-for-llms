"""
Poor man's llama-3.2-1b fine-tuning
"""

import torch
from peft import get_peft_model
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from tensors.data.datasets import CSDataset, make_data_collator
from tensors.data.utils import (
    dataset_map,
    gen_max_new_token_map,
    task_map,
    token_length_map,
)
from tensors.tensor_adapters import TensorAdapterConfig


def print_trainable_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
    )
    return {
        "trainable": trainable_params,
        "all": all_param,
        "trainable%": 100 * trainable_params / all_param,
    }


# -----------------------------------------------------------------------------

dataset_name = "common_170k"
training_ratio = 1.0

# -----------------------------------------------------------------------------

model_id = "unsloth/Llama-3.2-1B"
# type of the base model weights
base_dtype = torch.bfloat16

# -----------------------------------------------------------------------------

# decomposition
name = "kron"
# rank
R = 8
# active layers
target_modules = ["q_proj", "v_proj"]
# specify layer configs
layer_configs = {
    "q_proj": {
        "in_modes": [64, 32],  # 2048 features
        "out_modes": [64, 32],
    },
    "v_proj": {
        "in_modes": [64, 32],
        "out_modes": [32, 16],  # 512 features
    },
}

# -----------------------------------------------------------------------------

args = {
    # gradient checkpoint
    "gradient_checkpointing": False,
    # number of epochs
    "num_train_epochs": 1,
    # micro-batch and batch sizes
    "per_device_train_batch_size": 8,
    "per_device_eval_batch_size": 8,
    "gradient_accumulation_steps": 16,
    # optimizer parameters
    "warmup_steps": 0.05,
    "weight_decay": 0.1,
    "learning_rate": 3e-4,
    "lr_scheduler_type": "cosine",
    "max_grad_norm": 1.0,
    # compliation
    "torch_compile": True,
    "torch_compile_mode": "reduce-overhead",
    # mixed precision training
    "bf16": True,
    "tf32": True,
    # evaluation
    "metric_for_best_model": "eval_loss",
    "eval_on_start": True,
    "eval_strategy": "steps",
    "eval_steps": 5,
    # logging
    "logging_strategy": "steps",
    "logging_steps": 1,
    # checkpoint
    "save_only_model": True,
    "save_strategy": "best",
    "save_total_limit": 1,
}

# -----------------------------------------------------------------------------


def main():

    max_token_length = token_length_map[dataset_name]
    max_new_token_length = gen_max_new_token_map[dataset_name]

    # load all splits
    train_dataset = CSDataset(
        dataset_map[dataset_name],
        "train",
        task_map[dataset_name],
        training_ratio=training_ratio,
    )
    valid_dataset = CSDataset(
        dataset_map[dataset_name], "valid", task_map[dataset_name]
    )

    # llama model
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=base_dtype)

    for param in model.parameters():
        param.requires_grad = False  # freeze the model - train adapters later
        if param.ndim == 1:
            # cast the small parameters (e.g. layernorm) to fp32 for stability
            param.data = param.data.to(torch.float32)

    class CastOutputToFloat(nn.Sequential):
        def forward(self, input):
            return super().forward(input).to(torch.float32)

    model.lm_head = CastOutputToFloat(model.lm_head)

    # peft config
    config = TensorAdapterConfig(
        task_type="CAUSAL_LM",
        name=name,
        R=R,
        target_modules=target_modules,
        layer_configs=layer_configs,
    )

    # peft model
    model = get_peft_model(model, config)
    print_trainable_parameters(model)

    # tokenizers
    left_tokenizer = AutoTokenizer.from_pretrained(
        model_id, padding_side="left", use_fast=False
    )
    right_tokenizer = AutoTokenizer.from_pretrained(
        model_id, padding_side="right", use_fast=False
    )

    training_args = TrainingArguments(remove_unused_columns=False, **args)

    data_collator = make_data_collator(
        left_tokenizer, right_tokenizer, max_token_length, max_new_token_length
    )

    trainer = Trainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        args=training_args,
        data_collator=data_collator,
    )

    print("Start training...")

    trainer.train()


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    main()
