# Run reports for router and decision runs

Router and decision runs train a small head on a frozen backbone, so their run page shows the model rather than step metrics. The pages in grad's web UI and the Gradiated console read only through the public API:

- the run's `eval_report` (`GET /v1/runs/{id}`): small summaries, at most about 64 KiB per section;
- its held-out examples (`GET /v1/runs/{id}/examples`), which are kept apart from the run row.

This page is version 1 of that contract. Every section carries `"version": 1`. A missing or `null` field shows as "—", and newer trainers may add fields. Every held-out number comes from the **report fold**, which is never used for any choice, unless the field is named `selection_*`.

## What the page reads without the trainer

- **The page kind:** `run.recipe_kind`. `router` and `decision` get the recipe view; every other recipe keeps the general page.
- **The router's request:** candidates, prices, fallback and `max_quality_drop` come from `resolved_config.recipe_params`.
- **Label source:** `recipe_params.rubric`.
  - A string is a score name on the records.
  - A list is judge or validator rubric items, scored by the labeling eval `resolved_config.label_eval_id`.
  - Without a rubric, each record's only score is the label.

## `eval_report` of a router run

The router recipe also writes these top-level fields:

| Field | What it holds |
|---|---|
| `candidates`, `fallback_model`, `fallback_quality`, `routes_any_traffic` | The candidates, the fallback and the fallback's quality. |
| `eval_loss`, `selection_eval_loss` | Masked BCE on the report fold and on the selection fold. |
| `pareto_summary` | The chosen operating point: `policy`, `threshold` or `lambda`, `offload_rate`, `cost_savings_pct`, `quality_drop` and its `quality_drop_ci95`, `ece`. |
| `pareto_curve[]` | The quality-vs-cost frontier, at most 25 points. |
| `candidate_breakdown{model}` | For each candidate: success rate, routed share, quality when routed, cost, mean predicted probability, temperature and ECE. |
| `baselines` | `fallback`, `router` and `oracle`. |

`cost_savings_pct` and `offload_rate` are fractions in [0, 1].

`eval_report.router`:

```jsonc
{
  "version": 1,
  "backbone": {"model": "qwen/qwen3.5-2b", "revision": "<sha>", "layer": 12, "frozen": true, "max_seq_len": 8192},
  "head": {"kind": "mlp", "hidden": 256, "activation": "gelu_erf", "layer_norm_eps": 1e-5},
  "data": {
    "records": 1234,
    "prompts": {"train": 800, "selection": 100, "report": 100},
    "skipped": {"no_prompt": 0, "unscored": 12, "not_a_candidate": 3},
    "masked_pairs": 57,
    "complete_report_prompts": 96
  },
  "training": {
    "lr_grid": [3e-4, 1e-3], "lr": 1e-3,
    "best_epoch": 14, "epochs_run": 22, "max_epochs": 100, "patience": 8, "early_stopped": true,
    "curves": [{"lr": 1e-3, "epochs": [{"epoch": 1, "train_loss": 0.61, "selection_loss": 0.64}]}]
  },
  "calibration": {
    "all": [{"lo": 0.0, "hi": 0.1, "count": 12, "mean_predicted": 0.06, "mean_observed": 0.08}],
    "candidates": {"<model>": []}
  }
}
```

- **`masked_pairs`** counts (prompt, candidate) pairs without a score. They are left out of the loss and are not failures.
- **Curves:** each LR in the sweep gets one curve. `train_loss` is the masked BCE on the train fold, in eval mode, at the end of each epoch. `selection_loss` is the early-stopping metric. Without a selection fold, `selection_loss` is `null`.
- **Resumes:** the checkpoint keeps the fitted head's curves. A legacy checkpoint without that history has empty `training.curves` and a warning. Held-out calibration is still computed from the restored head.
- **Calibration:** ten equal-width bins of calibrated P(success) on the report fold.

## `eval_report` of a decision run

The decision recipe writes `heads{question}` with these fields:

- `type`, `examples`, `accuracy`, `ece`, `temperature`, `nll`, `init` and `lr`;
- `brier` and `auroc` for yes/no questions;
- `macro_f1`, `per_option` and `confusion_matrix` for choice and score questions;
- `mae` and `qwk` for score questions;
- `zero_shot`, the same metrics for linden-1 answering zero-shot.

`eval_report.decision`:

```jsonc
{
  "version": 1,
  "backbone": {"model": "gradiated/linden-1", "revision": "<bf16 sha>", "serving_revision": "<fp8 sha>", "frozen": true, "max_seq_len": 8192},
  "head": {"kind": "residual_mlp", "hidden": 256},
  "data": {"records": 900, "skipped": {"unanswered": 4, "too_long": 2}},
  "questions": {
    "<name>": {
      "type": "choice | noul | score",
      "text": "Which team should handle it?",
      "options": ["billing", "technical", "account"],
      "option_text": {"billing": "Charges, refunds, invoices"},
      "examples": {"train": 600, "selection": 70, "report": 70},
      "labels": {"train": {"billing": 300}, "report": {"billing": 35}},
      "training": {
        "init": "residual", "lr": 1e-3, "best_epoch": 9, "epochs_run": 21, "patience": 12, "early_stopped": true,
        "zero_shot_selection_loss": 0.81, "selection_loss": 0.42,
        "curves": [{"init": "residual", "lr": 3e-4, "epochs": [{"epoch": 0, "train_loss": 0.9, "selection_loss": 0.81}]}]
      },
      "calibration": [{"lo": 0.0, "hi": 0.1, "count": 3, "mean_predicted": 0.05, "mean_observed": 0.0}]
    }
  }
}
```

- **Question order:** `questions` follows the bundle order.
- **Labels:** yes/no counts go under `"true"` and `"false"`; a label counts as `"true"` at ≥ 0.5.
- **Curves:** there is one curve per (init, LR) pair. Epoch 0 is the state before any step; with the residual init, that is zero-shot linden-1. `best_epoch: 0` means the zero-shot state was kept.
- **Unanswered questions:** a question without training answers has `training: null`.
- **Calibration:** ten bins on the report fold. Yes/no questions bin P(true) against the label; choice and score questions bin confidence against correctness. Empty bins are left out.
- **Options:** choice keys, `true`/`false` for yes/no, and score levels by name when every level is a distinct string of at most 40 characters; otherwise score levels are `1`..`K` and their wording goes in `option_text`. Labels and the examples' answers use the same names.
- **Levels:** a score question trained from a schema (`DecisionModelRecipe(schema=...)`) also has `levels`, each level's native value in order (`[1, 2, 3, 4, 5]`, `["low", "mid", "high"]`). The run page's typed snippets use them to give the score field the trained scale.
- **Text:** `text` is the question's instructions, and `option_text` holds the option descriptions (at most 2,000 and 500 characters).
- **Size:** the trainer keeps the section under 60 KiB. If it would be larger, it first drops the curves of runs it didn't keep, then thins the kept curves to 12 points (keeping the first, best and last epochs), then drops calibration and shortens the wording. A warning says when this happened.

The decision recipe's examples are the held-out records, report fold first. Each answer holds every question the record answered. A record's `messages` are what linden-1 read: a chat state as is, anything else as one user message (JSON for structured states), with each message cut to 2,000 characters. The trainer keeps the input of the first 1,500 held-out records.

## Held-out examples

### How the trainer sends them

A recipe task may define `report_examples() -> list[dict]`. The runner calls it after `final_report()` and bounds the result (`grad_trainer/run_examples.py`). The worker then sends the examples with a `completed` completion (`CompleteTrainerJobRequest.examples`). The server stores them in `grad_run_examples`.

Bounds:

| Limit | Value |
|---|---|
| Examples | 500 |
| Messages per example | 24: a leading system message and the latest others |
| Characters per message | 4,000: the last message keeps its end, the others their start |
| Size of one example | 32 KiB |
| Size of all examples | 4 MiB |

Shortened examples have `truncated: true`. The server refuses oversized examples with `422`.

The report fold goes first, then the selection fold.

### `RunExample`

```jsonc
{
  "id": "e17", "record_id": "rec_abc", "session_id": null, "fold": "report",
  "messages": [{"role": "user", "content": "..."}], "truncated": false,
  "router": {
    "scores": {"claude-sonnet-5-5": 1.0, "claude-opus-5-5": 1.0},
    "probabilities": {"claude-sonnet-5-5": 0.83, "claude-opus-5-5": 0.91},
    "pick": "claude-sonnet-5-5",
    "oracle": "claude-sonnet-5-5",
    "quality_kept": true,
    "cheaper": true
  },
  "decision": null
}
```

A router example holds:

- `scores`: the labels. A candidate left out was not scored.
- `probabilities`: calibrated P(success) per candidate.
- `pick`: the router's choice at the chosen threshold or λ.
- `oracle`: the cheapest candidate that keeps the fallback's score, or `null` unless every candidate was scored.
- `quality_kept`: whether `scores[pick] >= scores[fallback]`.
- `cheaper`: whether the pick costs less than the fallback, or `null` without prices.

A decision example's `decision.answers{question}` holds `gold` (and `gold_soft` for a soft yes/no label), `predicted`, `probabilities`, `confidence`, `correct`, and `expected` for score questions. It includes only the questions that record answered.

### `GET /v1/runs/{id}/examples`

| Parameter | What it does |
|---|---|
| `limit` | 1 to 500, default 50. |
| `cursor` | Pages through the results. |
| `q` | Case-insensitive text in a message or the record id. |
| `filter` | For routers: `disagree` (the pick is not the oracle's), `cheap` (not sent to the fallback), `strong` (sent to the fallback), `quality_lost`. For decision runs: `wrong`, `low_confidence` (confidence below 0.6). |
| `question` | Decision runs: only examples that answered this question. |
| `class` | With `question`: only examples whose label is this option. |

The response is `{run_id, available, total, data, next_cursor}`. `available` is `false` for runs that recorded no examples.

The SDKs: `client.runs.examples()` (Python), `run.examples()` (TypeScript), `client.Runs.Examples` (Go), `client.runs().examples()` (Rust).
