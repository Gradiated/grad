# IFEVAL

[Source and revision](https://huggingface.co/datasets/google/IFEval/tree/966cd89545d6b6acfd7638bc708b98261ca58e84) · default · train

The score is the fraction of verifiable constraints satisfied per prompt, averaged over prompts. This differs from strict prompt-level accuracy. Grad pins the import and validator in the server's benchmark registry. Keep this split out of training.

```sh
grad benchmarks pull grad/ifeval
grad datasets import benchmark ifeval
grad eval --models qwen/qwen3.5-2b --benchmark ifeval --limit 8 --plan
```

Replace `--plan` with `--wait` to run. Remove the limit for the full split.
