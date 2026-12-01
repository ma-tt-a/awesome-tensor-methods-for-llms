import math

import evaluate
import pytest
import torch as t
import torch.backends.opt_einsum
from datasets import load_dataset
from peft import TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from tensors.tensor_adapters import TensorAdapterConfig


@pytest.mark.parametrize("name", ["kron", "tt", "ttm"])
def test_bert_mrpc_finetuning(name, tmp_path):
    set_seed(42)
    model_id = "google-bert/bert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    def tokenize(batch):
        encoded = tokenizer(
            batch["sentence1"],
            batch["sentence2"],
            truncation=True,
            max_length=128,
        )
        encoded["labels"] = batch["label"]
        return encoded

    train_dataset, validation_dataset = [
        split.map(tokenize, batched=True, remove_columns=split.column_names)
        for split in load_dataset(
            "nyu-mll/glue",
            "mrpc",
            split=["train", "validation"],
        )
    ]
    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=2)
    model = get_peft_model(
        model,
        TensorAdapterConfig(
            name=name,
            in_modes=[24, 32],
            out_modes=[24, 32],
            R=8,
            target_modules=["query", "value"],
            modules_to_save=["classifier"],
            task_type=TaskType.SEQ_CLS,
        ),
    )
    initial_adapter_weights = {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and ".tensor_adapter." in name
    }
    assert initial_adapter_weights, "No trainable tensor adapter parameters"

    metric = evaluate.load("glue", "mrpc")

    def compute_metrics(prediction):
        return metric.compute(
            predictions=prediction.predictions.argmax(axis=-1),
            references=prediction.label_ids,
        )

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(tmp_path / name),
            num_train_epochs=1,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            learning_rate=3e-4,
            weight_decay=0.01,
            warmup_steps=0.05,
            save_strategy="no",
            logging_strategy="epoch",
            report_to="none",
            seed=42,
        ),
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    device = trainer.args.device
    print(f"Running on {device}")
    assert all(parameter.device == device for parameter in model.parameters()), (
        f"Some model parameters are not on the Trainer device {device}"
    )
    before = trainer.evaluate()
    result = trainer.train()
    after = trainer.evaluate()

    assert trainer.state.epoch == pytest.approx(1.0)
    assert math.isfinite(result.training_loss)
    assert any(
        not t.equal(initial_adapter_weights[name], parameter.detach().cpu())
        for name, parameter in model.named_parameters()
        if name in initial_adapter_weights
    ), f"{name}: tensor adapter weights did not change"
    assert after["eval_f1"] > before["eval_f1"], (
        f"{name}: validation F1 did not improve: "
        f"{before['eval_f1']:.4f} -> {after['eval_f1']:.4f}; "
        f"accuracy: {before['eval_accuracy']:.4f} -> {after['eval_accuracy']:.4f}"
    )
