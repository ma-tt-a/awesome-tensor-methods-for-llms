import os
from enum import Enum
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
WORKSPACE = REPO.parent.parent if REPO.parent.name == "worktrees" else REPO.parent
DATA_DIR = Path(os.environ.get("TENSOR_DATA_DIR", WORKSPACE / "data"))


class TASK_TYPE(Enum):
    COMMONSENSE = ("common_170k",)
    BOOLQ = ("boolq",)


token_length_map = {
    "common_170k": 256,
    "boolq": 256,
    "piqa": 256,
    "siqa": 256,
    "hellas": 512,
    "winog": 256,
    "arce": 256,
    "arcc": 256,
    "obqa": 256,
}

gen_max_new_token_map = {
    "common_170k": 16,
    "boolq": 16,
    "piqa": 16,
    "siqa": 16,
    "hellas": 16,
    "winog": 16,
    "arce": 16,
    "arcc": 16,
    "obqa": 16,
}

dataset_map = {
    "common_170k": os.path.join(DATA_DIR, "commonsense"),
    "boolq": os.path.join(DATA_DIR, "commonsense", "eval_sets", "boolq"),
    "piqa": os.path.join(DATA_DIR, "commonsense", "eval_sets", "piqa"),
    "siqa": os.path.join(DATA_DIR, "commonsense", "eval_sets", "social_i_qa"),
    "hellas": os.path.join(DATA_DIR, "commonsense", "eval_sets", "hellaswag"),
    "winog": os.path.join(DATA_DIR, "commonsense", "eval_sets", "winogrande"),
    "arce": os.path.join(DATA_DIR, "commonsense", "eval_sets", "ARC-Easy"),
    "arcc": os.path.join(DATA_DIR, "commonsense", "eval_sets", "ARC-Challenge"),
    "obqa": os.path.join(DATA_DIR, "commonsense", "eval_sets", "openbookqa"),
}

task_map = {
    "common_170k": TASK_TYPE.COMMONSENSE,
    "boolq": TASK_TYPE.BOOLQ,
    "piqa": TASK_TYPE.BOOLQ,
    "siqa": TASK_TYPE.BOOLQ,
    "hellas": TASK_TYPE.BOOLQ,
    "winog": TASK_TYPE.BOOLQ,
    "arce": TASK_TYPE.BOOLQ,
    "arcc": TASK_TYPE.BOOLQ,
    "obqa": TASK_TYPE.BOOLQ,
}

TEMPLATE = """Below is an instruction that describes a task. Write a response that appropriately completes the request.  

### Instruction:
{cinput}

### Response:
{target}"""


def format_causal_input(
    batch,
    left_tokenizer,
    right_tokenizer,
    max_token_length,
    for_test=False,
    return_query_token=False,
    target_length=16,
):
    bos_token = left_tokenizer.bos_token
    eos_token = left_tokenizer.eos_token
    inputs = batch["input"]

    # optionally tokenize query
    if return_query_token:
        query_tokenized = right_tokenizer(
            batch["input"],
            add_special_tokens=False,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_token_length,
        )
        return query_tokenized

    if for_test:
        # evaluation input (without target)
        inference_input = [
            TEMPLATE.format(cinput=cinput, target="") for cinput in inputs
        ]
        # only bos token for eval
        bos_concat_input = [f"{bos_token}{cinput}" for cinput in inference_input]
        # tokenize evaluation input: [10, 20, 30] -> [PAD, PAD, 10, 20, 30]
        inference_tokenized = left_tokenizer(
            bos_concat_input,
            add_special_tokens=False,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_token_length,
        )
        return inference_tokenized, None

    context_input = [
        bos_token + TEMPLATE.format(cinput=cinput, target="") for cinput in inputs
    ]
    targets = [t.strip() + eos_token for t in batch["target"]]
    context_tokens = left_tokenizer(
        context_input,
        add_special_tokens=False,
        max_length=max_token_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    target_tokens = right_tokenizer(
        targets,
        add_special_tokens=False,
        return_tensors="pt",
        padding="max_length",
        max_length=target_length,
        truncation=True,
    )
    lm_input = context_tokens.copy()
    # input is [PAD, PAD, P1, P2 | A, B, PAD, PAD]
    lm_input["input_ids"] = torch.cat(
        (lm_input["input_ids"], target_tokens["input_ids"]), dim=1
    )
    lm_input["attention_mask"] = torch.cat(
        (lm_input["attention_mask"], target_tokens["attention_mask"]), dim=1
    )
    # copy all context tokens and replace them with PAD
    lm_target = context_tokens.copy()["input_ids"]
    lm_target[:, :] = left_tokenizer.pad_token_id
    # [P1 P2 P3] -> [PAD, PAD, PAD, TARGET_TOKENS]
    lm_target = torch.cat((lm_target, target_tokens["input_ids"]), dim=1)

    return lm_input, lm_target
