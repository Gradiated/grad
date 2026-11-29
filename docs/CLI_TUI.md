# Following a run in the terminal

`grad train --wait`, `grad runs watch RUN`, `grad runs wait` and `grad runs resume --wait` open this view when stdin and stdout are a terminal. The phase line says what the run is doing and for how long: waiting for a GPU (with the number of workers online once the server reports it), starting (on a named GPU when known), loading the model, training, evaluating, uploading. After an interruption (the GPU was reclaimed, the worker was lost) the event log carries the server's message and the phase line says where the next attempt resumes. Servers that don't report lifecycle phases yet get the same view, with the phase derived from the run's status and metric stream.

The screen is calm on purpose: plain text in your terminal's own colours, secondary text dimmed, one accent (cyan) for what is moving, magenta for the eval series, and green, yellow and red only for state. It never paints a background, so it reads the same on light and dark themes; `NO_COLOR` turns colour off. Frames are drawn inside synchronized updates and only changed cells are written, so nothing flickers, over SSH and in tmux too. The plain eval loss lives in the chart and the checkpoints table; the event log keeps to phases, attempts, warnings, worker messages and recipe metrics (offload and saving for the router, accuracy and ECE for decision models, recall@k for embeddings).

The capture below is a `TestBackend` dump of a recorded run from the test harness (reference worker, `test/tiny-qwen3`, hence the tiny model and the high throughput), at step 640 of 1,062 in a 100x30 terminal. It is the `wide` render snapshot in `cli/tests/snapshots/tui/`, and a test keeps this page in sync with it.

```text
 support-sft  run_c0eec7e24c43a921208e88c2                             started 2026-11-27 14:11 UTC
 recipe sft   model test/tiny-qwen3   dataset support-prod@1                            elapsed 10s

 ⠼ Training  for 10s                                                                   attempt 1/10

 step  640 / 1,062       ━━━━━━━━━━━━━━━━━━━━━━━━━─────────────────   60%   262.7k tok/s  ·  ETA 7s
 cost  $0.0096 / $0.05   ━━━━━━━━──────────────────────────────────   19%   9.6k tokens

 ╭ Loss ──────────────────────────────────── ━ train 0.6194   ━ eval 0.6195   ● best 0.6195 @ 640 ╮
 │ 0.699 ⣀⢀⡀                                                                                      │
 │         ⠈⠑⠢⢄⡀                                                                                  │
 │             ⠈⠑⠒⠤⣀⡀                                                                             │
 │                  ⠉⠑⠒⠤⣀⡀                                                                        │
 │                       ⠉⠑⠒⠢⢄⡀                                                                   │
 │ 0.656                      ⠈⠑⠒⠤⠤⣀⡀                                                             │
 │                                 ⠈⠈⠉⠒⠒⠤⢄⣀                                                       │
 │                                         ⠉⠉⠒⠢⠤⣀⡀                                                │
 │                                               ⠈⠉⠉⠉⠒⠢⠤⢄⣀⣀⡀ •                                    │
 │ 0.614                                                   ⠈⠉⠉                                    │
 │       0                                         step                                     1,062 │
 │    lr  ▃▆█▇▇▇▇▇▇▇▇▇▇▆▆▆▆▆▆▆▆▆▆▅▅▅▅▅▅▅▅▅▄▄▄▄▄▄▄▄▄▄▄▃▃▃▃▃▃▃▃▃ 3.6e-5                             │
 ╰────────────────────────────────────────────────────────────────────────────────────────────────╯
 ╭ Checkpoints ───────────────────╮ ╭ Events ─────────────────────────────────────────────────────╮
 │    step  eval loss             │ │  00:00  Run created                                         │
 │     580  0.6237                │ │  00:00  Starting                                            │
 │     600  0.6223                │ │  00:00  Training                                            │
 │     620  0.6209                │ │                                                             │
 │     640  0.6195   ● best       │ │                                                             │
 ╰────────────────────────────────╯ ╰─────────────────────────────────────────────────────────────╯
 q detach  c cancel  l logs  ? help                                                          ● live
```

Below 80x24 the view drops the panels for a compact layout:

```text
support-sft  run_c0eec7e24c43a921208e88c2
sft  ·  test/tiny-qwen3  ·  support-prod@1
⠼ Training  for 10s  ·  attempt 1/10
step  640 / 1,062       ━━━━━━━━━━━━━━━━━━────────────   60%
cost  $0.0096 / $0.05   ━━━━━━────────────────────────   19%
      262.7k tok/s  ·  ETA 7s  ·  9.6k tokens
loss  0.6194  best 0.6195 @ 640  █▇▇▆▆▆▅▅▅▄▄▄▃▃▃▃▂▂▂▂▁▁▁▁
────────────────────────────────────────────────────────────
 00:00  Run created
 00:00  Starting
 00:00  Training






q detach  c cancel  l logs  ? help
```

| Key            | Action                                                                     |
| -------------- | -------------------------------------------------------------------------- |
| `q` / `Esc` / `Ctrl-C` | Detach (exit `130`). The run keeps going; reattach with `grad runs watch`. |
| `c`            | Cancel the run, after a `y` to confirm.                                    |
| `l`            | Show or hide the full event log.                                           |
| `?` / `h`      | Help.                                                                      |

Attaching to a run that's already going (`grad runs watch`, or `grad train --wait` again) replays its event stream from the first event, so the chart and the log show the whole run, then follows it live; a dropped connection resumes after the last event id. The phase clock starts when the server says the phase began (`phase_since`, or the phase event), not when you attached. The chart always spans step 0 to the run's total steps: each series is cut to the plot's width with the lowest and highest point per column, and the y axis covers the 1st to 99th percentile once there are 100 points, so a few spikes don't flatten the curve; a clipped spike is a yellow dot on the edge. Before the first step the chart says what the run is doing ("Waiting for a GPU (2 workers online, all busy)…", "Loading the model…"). While the run is queued, the phase line shows the server's reason when it gives one (`queue_message`, live from the polled run): "Queued behind 3 runs", "Queued: workspace concurrency limit (8 running)", or "Waiting for a GPU with ≥46 GB; online workers have 24 GB".

When the run ends, the view closes and the usual summary prints on the normal screen: time, tokens and cost, the eval report, the artifact, and the download command. `--json`, `--plain` or `GRAD_NO_TUI=1`, and any non-terminal output (CI logs, pipes), keep the plain line readout.

The view is `cli/src/tui.rs`. Its render tests replay `cli/tests/fixtures/tui/sft-reference-run.json` (a recording of the run events stream) into the wide, standard (80x24), narrow, waiting, interrupted and finished layouts, plus a 1,691-step run attached at step 845 (`attached`); `GRAD_UPDATE_SNAPSHOTS=1 cargo test -p grad-cli tui` rewrites the snapshots and the two captures on this page.

## Trainers

A [trainer](TRAINER_API.md) is driven from an SDK op by op, so it has no full-screen view: `grad trainers show TRAINER` prints a snapshot of it and its latest ops (`--ops N`, 20 by default, at most 200; `--json` for `{trainer, ops}`), and `grad ui trn_…` opens its page in the web UI, which refreshes while it has ops pending. `grad trainers list` lists them newest first (`--search`, `--limit`, `--cursor`), and `grad trainers close TRAINER` runs the pending ops, saves the final state as a checkpoint and releases the GPU (`--abort` fails the pending ops instead). A name several trainers share shows the newest; `close` takes a name only when exactly one open trainer has it.

```text
$ grad trainers show grpo-math --ops 6
id          trn_7c2e4a91b03d5f6e8a1c2b3d
name        grpo-math
status      ready
model       qwen/qwen3-8b
adapter     lora rank 32 alpha 32
from        artifact math-sft@2026-11-28-1
step        42
ops         2 pending, next seq 133
tokens      2,614,000 at $1.20 / M
cost        $3.14 of $20.00 cap, $0.08 reserved
checkpoint  ckpt_7c2e4a910000000000000040
error       -
created     2026-11-29 09:14
closed      -

Last 6 ops (newest first):
SEQ  TYPE              STATUS   RESULT                                    TOKENS  TOOK
132  forward_backward  queued   -                                         -       queued
131  sample            running  -                                         -       running
130  optim_step        done     grad_norm 0.6057                          -       0.18s
129  forward_backward  done     loss 0.8555                               32.8k   2.45s
128  sample            done     32 samples                                28.8k   10s
127  save_state        done     checkpoint ckpt_7c2e4a910000000000000040  -       4.30s
more: grad trainers show trn_7c2e4a91b03d5f6e8a1c2b3d --ops 12
```

The result column is an op's headline: the loss of a `forward_backward` (or a `forward` with weights), an `optim_step`'s grad norm, the number of samples, the checkpoint a `save_state` wrote, the artifact an `export` made, or a failed op's `code: message`. A result over 256 KiB lives behind its `result_url`; fetch it with an SDK.
