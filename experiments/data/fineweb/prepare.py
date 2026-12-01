"""Stream a FineWeb-Edu subset into GPT-2-tokenized train/val.npy.
https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
"""

import os

import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

# Choose a source subset large enough for both budgets.
remote_name = "sample-10BT"
train_tokens = int(2.5e9)  # x billion tokens: int(x * 1e9)
val_tokens = int(10e6)

DATA_CACHE_DIR = os.path.dirname(__file__)


def write_split(documents, enc, split, token_budget):
    filename = os.path.join(DATA_CACHE_DIR, f"{split}.npy")
    temporary = filename + ".tmp"
    tokens_out = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.uint16, shape=(token_budget,)
    )
    written = 0
    try:
        with tqdm(
            total=token_budget, unit="tok", unit_scale=True, desc=split
        ) as progress:
            while written < token_budget:
                try:
                    doc = next(documents)
                except StopIteration as exc:
                    raise RuntimeError(
                        f"Source exhausted: {split} has {written:,}/{token_budget:,} "
                        "tokens. Choose a larger remote_name or smaller budgets."
                    ) from exc
                tokens = [enc.eot_token, *enc.encode_ordinary(doc["text"])]
                count = min(len(tokens), token_budget - written)
                tokens_out[written : written + count] = tokens[:count]
                written += count
                progress.update(count)
                # Discard the last document's tail so splits never share a document.
        tokens_out.flush()
    finally:
        # Close the mapping before renaming (also required on Windows).
        del tokens_out
    os.replace(temporary, filename)
    print(f"Saved {filename}: {written:,} tokens")


def main():
    if train_tokens <= 0 or val_tokens <= 0:
        raise ValueError("train_tokens and val_tokens must be positive")
    os.makedirs(DATA_CACHE_DIR, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    if enc.n_vocab > 2**16:
        raise ValueError("Token vocabulary does not fit uint16")
    documents = iter(
        load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name=remote_name,
            split="train",
            streaming=True,
        )
    )
    write_split(documents, enc, "val", val_tokens)
    write_split(documents, enc, "train", train_tokens)


if __name__ == "__main__":
    main()
