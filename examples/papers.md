# Fork a small-model experiment

These are runnable method adaptations. No published scores or public checkpoint access are implied. Use the Python SDK from this checkout and authenticate Grad. Each invocation starts a billed interactive trainer. GKD training also starts a frozen teacher with its own identical cap. The example uses a shared math prompt and Grad math equivalence grading. Supply JSONL with string fields `prompt` and `expected_output` (final answer only). [Sample shape](paper_math.jsonl) is for offline tests. A trivial task rarely yields useful reward variance.

From the repo root, replace the data paths and IDs with your own. The dollar limits below are examples per trainer, not cost estimates.

```bash
export PYTHONPATH=sdks/python
python examples/paper_experiments.py dr-grpo train.jsonl --steps 4 --cap 2
python examples/paper_experiments.py dr-grpo train.jsonl --steps 4 --cap 2 --treatment
python examples/paper_experiments.py dr-grpo heldout.jsonl --evaluate --model 'name@version' --cap 1
python examples/paper_experiments.py dr-grpo train.jsonl --checkpoint CHECKPOINT_ID --treatment --seed 99 --cap 2
```

Each sampling round takes the next eight prompts cyclically (or all for smaller sets), with four answers each. Homogeneous RL batches skip updates. Evaluate each artifact and the base on the same disjoint file with one greedy sample per prompt. For large evaluations split the file into shards and aggregate by sample count. Use an accessible adapter as `--model` for fresh optimizer state or a saved trainer checkpoint to carry optimizer state. The local input cursor and sampling schedule restart. Record the emitted config, file hash, IDs and SDK commit alongside the metrics. Saved checkpoints persist until deleted.

| Paper argument | Default | With `--treatment` | Scope |
| --- | --- | --- | --- |
| dr-grpo | Group-standardized, equal answer weights | Centered rewards, fixed token budget denominator | Length bias on Qwen3.5-2B |
| dapo | Upper clip 0.20 | Upper clip 0.28 | Two updates per rollout, Clip-Higher only |
| gkd | Reverse KL | Jensen-Shannon | Sampled on-policy estimators on Qwen3.5-0.8B with Qwen3.5-4B teacher, shared tokenizer required |

To check all six objective paths offline, run `PYTHONPATH=sdks/python python -m unittest discover -s sdks/python/tests -p test_paper_experiments.py`.
