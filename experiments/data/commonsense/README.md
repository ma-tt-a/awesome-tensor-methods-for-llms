# Commonsense reasoning data

Use the [LLM-Adapters data](https://github.com/AGI-Edgerunners/LLM-Adapters/tree/816657208af4db747803f87ba40a4c71383fed7a).

1. Save [`commonsense_170k.json`](https://github.com/AGI-Edgerunners/LLM-Adapters/blob/816657208af4db747803f87ba40a4c71383fed7a/ft-training_set/commonsense_170k.json) in this directory, next to `prepare.py`.
2. In the upstream [`dataset/` directory](https://github.com/AGI-Edgerunners/LLM-Adapters/tree/816657208af4db747803f87ba40a4c71383fed7a/dataset), open each of the eight task folders listed below. Save its raw `test.json` under `eval_sets/<task>/test.json` here, keeping the task name and case.
3. After the [environment setup](../../README.md#set-up-the-environment), run the following from the repository root.

```sh
cd experiments/data/commonsense
uv run --project ../../tensors --no-sync python prepare.py
```

After these steps, the directory structure should look like this:

```text
commonsense/
├── prepare.py
├── commonsense_170k.json
├── train.json
├── valid.json
└── eval_sets/
    ├── ARC-Challenge/test.json
    ├── ARC-Easy/test.json
    ├── boolq/test.json
    ├── hellaswag/test.json
    ├── openbookqa/test.json
    ├── piqa/test.json
    ├── social_i_qa/test.json
    └── winogrande/test.json
```

## License

See the [LLM-Adapters data license (ODC-By 1.0)](https://github.com/AGI-Edgerunners/LLM-Adapters/blob/816657208af4db747803f87ba40a4c71383fed7a/DATA_LICENSE) and the terms of the individual benchmark datasets.
