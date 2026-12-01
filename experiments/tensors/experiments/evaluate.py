"""
Evaluate a fine-tuned llama-3.2-1b model on one eval dataset.

Example:
    python experiments/evaluate.py boolq --checkpoint experiments/trainer_output/checkpoint-15
"""

import argparse
import re
from pathlib import Path

import torch
from peft import PeftModel
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from tensors.data.datasets import CSDataset, make_data_collator
from tensors.data.utils import (
    dataset_map,
    gen_max_new_token_map,
    task_map,
    token_length_map,
)
from tensors.tensor_adapters import TensorAdapterConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=sorted(dataset_map.keys() - {"common_170k"}))
    parser.add_argument("--checkpoint", type=Path, default=Path("out/commonsense"))
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # data
    dataset_name = args.dataset
    dataset = CSDataset(dataset_map[dataset_name], "test", task_map[dataset_name])
    max_new_tokens = gen_max_new_token_map[dataset_name]
    targets = [target.strip().lower().split()[-1] for target in dataset.targets]
    answers = "|".join(re.escape(target) for target in sorted(set(targets)))
    answer_pattern = re.compile(rf"\b(?:{answers})\b", re.IGNORECASE)

    # -------------------------------------------------------------------------
    # model
    model_id = "unsloth/Llama-3.2-1B"
    revision = None
    adapter_config = None
    if args.checkpoint.exists():
        adapter_config = TensorAdapterConfig.from_pretrained(str(args.checkpoint))
        model_id = adapter_config.base_model_name_or_path
        revision = adapter_config.revision
        print(f"Evaluating {args.checkpoint}")
    else:
        print(f"Checkpoint {args.checkpoint} missing, evaluating {model_id}")

    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    elif torch.xpu.is_available():
        device = "xpu"
        dtype = torch.bfloat16
    else:
        device = "cpu"
        dtype = torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=dtype
    )

    model.generation_config.max_length = None
    if adapter_config is not None:
        model = PeftModel.from_pretrained(
            model, str(args.checkpoint), config=adapter_config, torch_device="cpu"
        )
    model.to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(
        model_id, revision=revision, padding_side="left", use_fast=False
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.bos_token
    data_collator = make_data_collator(
        tokenizer, tokenizer, token_length_map[dataset_name], max_new_tokens
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=data_collator)

    # -------------------------------------------------------------------------
    # beam search and accuracy
    correct = 0
    offset = 0
    with torch.inference_mode():
        for batch in tqdm(loader, desc=dataset_name):
            batch = batch.to(device)
            generated = model.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                do_sample=False,
                num_beams=4,
            )
            new_tokens = generated[:, batch["input_ids"].shape[1] :]
            predictions = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            batch_targets = targets[offset : offset + len(predictions)]
            for prediction, target in zip(predictions, batch_targets, strict=True):
                answer = answer_pattern.search(prediction)
                correct += answer is not None and answer[0].lower() == target
            offset += len(predictions)

    print(
        f"{dataset_name} accuracy: {correct / len(dataset):.2%} ({correct}/{len(dataset)})"
    )


if __name__ == "__main__":
    main()
