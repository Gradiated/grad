# WINOGRANDE

[Source and revision](https://huggingface.co/datasets/allenai/winogrande/tree/01e74176c63542e6b0bcb004dcdea22d94fb67b5) · winogrande_xl · validation

Score the generated answer letter against the correct option. This measures zero-shot generation accuracy. It can differ from likelihood-based or few-shot scores. Grad pins the import and validator in the server's benchmark registry. Keep this split out of training.

```sh
grad benchmarks pull grad/winogrande
grad datasets import benchmark winogrande
grad eval --models qwen/qwen3.5-2b --benchmark winogrande --limit 8 --plan
```

Replace `--plan` with `--wait` to run. Remove the limit for the full split.
