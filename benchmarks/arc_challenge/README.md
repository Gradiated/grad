# ARC CHALLENGE

[Source and revision](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453) · ARC-Challenge · test

Score the generated answer letter against the correct option. This measures zero-shot generation accuracy. It can differ from likelihood-based or few-shot scores. Grad pins the import and validator in the server's benchmark registry. Keep this split out of training.

```sh
grad benchmarks pull grad/arc_challenge
grad datasets import benchmark arc_challenge
grad eval --models qwen/qwen3.5-2b --benchmark arc_challenge --limit 8 --plan
```

Replace `--plan` with `--wait` to run. Remove the limit for the full split.
