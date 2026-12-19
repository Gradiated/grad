# COMMONSENSE QA

[Source and revision](https://huggingface.co/datasets/tau/commonsense_qa/tree/94630fe30dad47192a8546eb75f094926d47e155) · default · validation

Score the generated answer letter against the correct option. This measures zero-shot generation accuracy. It can differ from likelihood-based or few-shot scores. Grad pins the import and validator in the server's benchmark registry. Keep this split out of training.

```sh
grad benchmarks pull grad/commonsense_qa
grad datasets import benchmark commonsense_qa
grad eval --models qwen/qwen3.5-2b --benchmark commonsense_qa --limit 8 --plan
```

Replace `--plan` with `--wait` to run. Remove the limit for the full split.
