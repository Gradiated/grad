<sub>2025 &nbsp; / &nbsp; REASONING</sub>

# DeepSeek-Prover-V2

Z. Z. Ren et al.

<p>
  <a href="https://console.gradiated.com/papers/deepseek-prover-v2/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2504.21801"><img src="../../docs/assets/deepseek-prover-v2-arxiv.svg" alt="arXiv 2504.21801"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Does an intermediate lemma help finish a proof?

There are two decisions in a proof by decomposition. Pick a useful intermediate fact and show how the goal follows from it. These steps can be taught separately.

## What the fork runs

The cold-start stage uses supplied Lean proof fragments. There is no Lean kernel in this example, so a generated proof still needs verification.

**Try this.** Hide the intermediate lemma at evaluation time and check the complete proof with Lean.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork deepseek-prover-v2 && cd deepseek-prover-v2
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [proofs tasks](../../environments/proofs/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
