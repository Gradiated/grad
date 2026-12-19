# Environments

Shared tasks and scoring logic live here. Each folder stands alone and can be reused by training or evaluation code. For a sandbox task, keep the Harbor task directory intact, including its instruction, environment and tests. A lightweight Python task can run in process.

- [Math reasoning](math-reasoning/) · single-turn Python task
- [Instructions](instructions/) · categories and demonstrations
- [Preferences](preferences/) · chosen and rejected answers with optional scores
- [Translation pairs](translation-pairs/) · contrastive translation examples
- [Worked math](worked-math/) · final answers, reasoning traces and optional counterexamples
- [Summary comparisons](summaries/) · Choose between a faithful short account and a plausible mistake. Compare section summaries with the final account.
- [Code edits](code-edits/) · Train on a commit message, the original code and the edited program. Generated code is never executed.
- [Multilingual instructions](multilingual/) · Compare an English-only sample with a mixture of parallel instructions.
- [Multiple feedback dimensions](feedback/) · Separate helpfulness from privacy and permission. Each pair includes two independent scores and a specific correction.
- [Information extraction](extraction/) · Turn a sentence and an extraction schema into labeled spans or relations.
- [Proof decomposition](proofs/) · Study how a short intermediate lemma can make the final proof easier. Targets are Lean text and require a separate Lean check.
- [Document search](search/) · Issue a search query, read the matching note, then answer with the name from that note. The local corpus makes retrieval repeatable.
- [Arithmetic tool](arithmetic-tool/) · Send a small integer expression to a calculator, read the result, then give a final answer. The parser accepts two operands and one operator.
- [Line world](line-world/) · Move a token along a number line using left and right actions. Feedback after each move shows the current position.
- [Editable memory](memory/) · Write one fact to a per-episode notebook. A second turn tests whether that fact helps answer a question.

These examples run in process with `grad.Environment`. Paper forks load `environment.py` and `tasks.jsonl`. The CLI's existing Harbor integrations are separate. A Harbor directory needs an adapter before it can serve as one of these paper environments.
