# TRUTHFULQA MC1

[Source and revision](https://huggingface.co/datasets/truthfulqa/truthful_qa/tree/741b8276f2d1982aa3d5b832d3ee81ed3b896490) · multiple_choice · validation

Score the generated answer letter against the correct option. This measures zero-shot generation accuracy. It can differ from likelihood-based or few-shot scores. Grad pins the import and validator in the server's benchmark registry. Keep this split out of training.

```sh
grad benchmarks pull grad/truthfulqa_mc1
grad datasets import benchmark truthfulqa_mc1
grad eval --models qwen/qwen3.5-2b --benchmark truthfulqa_mc1 --limit 8 --plan
```

Replace `--plan` with `--wait` to run. Remove the limit for the full split.
