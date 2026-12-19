# MMLU PRO

[Source and revision](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be) · default · test

Score the generated answer letter against the correct option. This measures zero-shot generation accuracy. It can differ from likelihood-based or few-shot scores. Grad pins the import and validator in the server's benchmark registry. Keep this split out of training.

```sh
grad benchmarks pull grad/mmlu_pro
grad datasets import benchmark mmlu_pro
grad eval --models qwen/qwen3.5-2b --benchmark mmlu_pro --limit 8 --plan
```

Replace `--plan` with `--wait` to run. Remove the limit for the full split.
