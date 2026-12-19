# OPENBOOKQA

[Source and revision](https://huggingface.co/datasets/allenai/openbookqa/tree/388097ea7776314e93a529163e0fea805b8a6454) · main · test

Score the generated answer letter against the correct option. This measures zero-shot generation accuracy. It can differ from likelihood-based or few-shot scores. Grad pins the import and validator in the server's benchmark registry. Keep this split out of training.

```sh
grad benchmarks pull grad/openbookqa
grad datasets import benchmark openbookqa
grad eval --models qwen/qwen3.5-2b --benchmark openbookqa --limit 8 --plan
```

Replace `--plan` with `--wait` to run. Remove the limit for the full split.
