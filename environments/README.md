# Environments

Shared tasks and scoring logic live here. Each folder stands alone and can be reused by training or evaluation code. For a sandbox task, keep the Harbor task directory intact, including its instruction, environment and tests. A lightweight Python task can run in process.

- [Math reasoning](math-reasoning/) · single-turn Python task

- [Instructions](instructions/) · categories and demonstrations
- [Preferences](preferences/) · chosen and rejected answers with optional scores
- [Translation pairs](translation-pairs/) · contrastive translation examples
- [Worked math](worked-math/) · final answers, reasoning traces and optional counterexamples

These examples run in process with `grad.Environment`. Paper forks load `environment.py` and `tasks.jsonl`. The CLI's existing Harbor integrations are separate. A Harbor directory needs an adapter before it can serve as one of these paper environments.
