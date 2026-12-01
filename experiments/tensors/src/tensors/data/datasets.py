import json
import os
from functools import partial

import numpy as np
import torch

from tensors.data.utils import TASK_TYPE, TEMPLATE, format_causal_input


def load_json_data(dataset_path, split) -> list:
    """
    Read data from dataset file.
    """
    file_path = f"{dataset_path}/{split}.json"
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"can not find dataset file : {file_path}")
    with open(file_path, encoding="utf-8") as file:
        return json.load(file)


def data_collator(
    features, left_tokenizer, right_tokenizer, max_token_length, max_new_token_length
):
    batchfied_features = {}
    keys = features[0].keys()
    for key in keys:
        batchfied_features[key] = [f[key] for f in features]
    split = batchfied_features["split"][0]
    for_inference = split == "test"
    lm_input, lm_target = format_causal_input(
        batchfied_features,
        left_tokenizer,
        right_tokenizer,
        max_token_length=max_token_length,
        for_test=for_inference,
        target_length=max_new_token_length,
    )
    # Replace target pad to -100
    if for_inference:
        batch = lm_input
    else:
        assert lm_target is not None
        lm_target_ce = lm_target.clone()
        lm_target_ce[lm_target_ce == left_tokenizer.pad_token_id] = -100
        batch = {**lm_input, "labels": lm_target_ce}
    return batch


def make_data_collator(
    left_tokenizer, right_tokenizer, max_token_length, max_new_token_length
):
    return partial(
        data_collator,
        left_tokenizer=left_tokenizer,
        right_tokenizer=right_tokenizer,
        max_token_length=max_token_length,
        max_new_token_length=max_new_token_length,
    )


class CSDataset(torch.utils.data.Dataset):
    def __init__(self, data_path, split, task_type: TASK_TYPE, training_ratio=1.0):
        self.path = data_path
        if split == "valid" and task_type == TASK_TYPE.BOOLQ:
            load_split = "test"
        else:
            load_split = split
        assert task_type in [TASK_TYPE.BOOLQ, TASK_TYPE.COMMONSENSE], (
            "Only Commonsense and BoolQ types are supported."
        )
        dataset = load_json_data(data_path, load_split)
        if training_ratio < 1.0:
            dataset = dataset[: int(len(dataset) * training_ratio)]
        else:
            dataset = dataset[:]
        inputs = [d["instruction"] for d in dataset]
        targets = [d["output"] for d in dataset]
        self.inputs = inputs
        self.targets = targets
        self.split = split
        self.task_type = task_type
        assert len(inputs) == len(targets)

    def length_analysis(self, tokenizer):
        inputs = self.inputs
        targets = self.targets
        tokenized_input_x = tokenizer(inputs)
        input_ids = tokenized_input_x["input_ids"]
        tokenized_target = tokenizer(targets)
        target_ids = tokenized_target["input_ids"]
        tokenized_combined = tokenizer([x + y for x, y in zip(inputs, targets)])
        combined_input_ids = tokenized_combined["input_ids"]
        input_ids_length = np.asarray([len(i) for i in input_ids])
        target_ids_length = np.asarray([len(i) for i in target_ids])
        combined_ids_length = np.asarray([len(i) for i in combined_input_ids])
        print(f"""
        ----split: {self.split}----
        min input length: {min(input_ids_length)}
        mean input length: {input_ids_length.mean()}
        max input length: {max(input_ids_length)}
        min target length: {min(target_ids_length)}
        mean target length: {target_ids_length.mean()}
        median combined length: {np.median(target_ids_length)}
        max target length: {max(target_ids_length)}
        """)
        print(f"""
        
        min combined length: {min(combined_ids_length)}
        mean combined length: {combined_ids_length.mean()}
        median combined length: {np.median(combined_ids_length)}
        max combined length: {max(combined_ids_length)}
        """)

        template_ids = tokenizer(TEMPLATE)
        input_ids = template_ids["input_ids"]
        input_ids_length = len(input_ids)
        print("TEMPLATE: ", input_ids_length)

    def __getitem__(self, idx):
        input = self.inputs[idx]
        target = self.targets[idx]
        return {
            "input": input,
            "target": target,
            "split": self.split,
        }

    def __len__(self):
        return len(self.inputs)
