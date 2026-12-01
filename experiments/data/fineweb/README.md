# FineWeb-Edu

The pre-training experiment uses [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), subset `sample-10BT`. The preparation script streams this subset from Hugging Face and tokenizes it with the GPT-2 tokenizer using `tiktoken`.

After the [environment setup](../../README.md#set-up-the-environment), run the following from the repository root.

```sh
cd experiments/tensors
uv run --no-sync python ../data/fineweb/prepare.py
```

The script writes the validation split first, then the training split. It saves the outputs next to `prepare.py` in this directory.

## License

See the [FineWeb-Edu license information](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu#licensing-information) and the [Common Crawl Terms of Use](https://commoncrawl.org/terms-of-use).
