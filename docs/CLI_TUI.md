# Terminal UI & Trainer Inspection

Running `grad train --wait`, `grad runs watch RUN`, `grad runs wait RUN`, or `grad runs resume RUN --wait` in an interactive terminal opens a live full-screen monitor.

Use `grad runs watch RUN --progress-jsonl` to stream progress to an agent or script as one JSON object per line. `grad train --wait --progress-jsonl`, `grad runs wait RUN --progress-jsonl` and `grad runs resume RUN --wait --progress-jsonl` use the same stream. A managed run emits a `snapshot`, its typed run events, then a `result` or `error`. Interactive trainer watches emit changing `snapshot` records followed by a `result` or `error`. The ordinary `--json` flag still returns a single final envelope. After a successful run the terminal summary shows the results and the exact `grad runs view RUN` and `grad deploy RUN` commands where applicable.

It displays the active phase and elapsed time (queued with queue position or GPU requirements, starting, loading weights, training, evaluating, uploading), step and budget progress bars, train/eval loss curves with a learning-rate sparkline, checkpoints, and the event log. When a run is interrupted by a spot reclaim or worker loss, the event log records the reason and the phase line tracks the new attempt.

The display uses only your terminal's native ANSI palette with no painted background, so it adapts cleanly to light and dark themes (`NO_COLOR=1` disables color entirely). Updates render cleanly over SSH and inside tmux without flicker.

## Wide layout (≥ 80×24)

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

## Compact layout (< 80×24)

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

## Keybindings

| Key | Action |
| --- | --- |
| `q` / `Esc` / `Ctrl-C` | Detach (exit `130`). The run continues on the server; reattach anytime with `grad runs watch RUN`. |
| `c` | Cancel the run (press `y` to confirm). |
| `l` | Toggle the full-screen event log. |
| `?` / `h` | Toggle the help overlay. |

## Attaching, reconnecting, and non-interactive output

- **Reattaching:** `grad runs watch RUN` replays the run's event stream from the start so the chart and log show the full run before switching to live updates. Dropped connections resume seamlessly from the last event ID.
- **Readable scales:** the loss chart spans step `0` to total steps and auto-scales to the 1st–99th percentile once 100+ points arrive, marking clipped spikes as yellow dots on the edge so outliers never flatten the curve.
- **Queue visibility:** while waiting for compute, the phase line shows the server's queue reason (for example `"Queued behind 3 runs"`, `"Queued: workspace concurrency limit (8 running)"`, or `"Waiting for a GPU with ≥46 GB; online workers have 24 GB"`).
- **Completion & scripting:** when the run finishes, the view closes and prints a compact styled summary (model, recipe, steps, cost, eval metrics, held-out loss improvement, artifact ID, and download/deploy commands). `grad datasets import`, `grad train --plan`, and `grad deploy` use the same native-ANSI styling and live inline spinners/progress bars in interactive terminals. Pass `--plain`, `--json`, or set `GRAD_NO_TUI=1` (or pipe output in CI) for line-oriented output without TUI or inline spinners; set `NO_COLOR=1` to disable ANSI color only.

## Inspecting interactive trainers

Interactive [trainers](TRAINER_API.md) are driven op by op from an SDK, so the CLI provides snapshot inspection and lifecycle controls:

- `grad runs list --kind interactive [--search TEXT] [--limit N]` - list trainers newest first.
- `grad runs get TRAINER [--ops N]` - print status, budget, latest checkpoint, and the newest `N` ops (default 20, max 200; `--json` outputs `{trainer, ops}`).
- `grad runs stop TRAINER [--abort]` - drain pending ops, save the final checkpoint, and release the GPU (`--abort` fails queued ops immediately).
- `grad runs view TRAINER` - open the live trainer page in the web UI ([Opening pages in the web UI](#opening-pages-in-the-web-ui)).

```text
$ grad runs get grpo-math --ops 6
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
more: grad runs get trn_7c2e4a91b03d5f6e8a1c2b3d --ops 12
```

When a trainer name matches multiple sessions, `get` and `view` show the newest; `stop` requires a name to match a single open trainer (or pass its `trn_...` ID, or `--latest`). Results over 256 KiB are stored behind `result_url` and fetched via an SDK.

## Deploying on Gradiated Cloud

`grad deploy REF` publishes an artifact as a version of a model served on Gradiated Cloud, waits until serving has loaded and tested it, makes it the production version, and prints how to call it (curl and Python). It uses the routes the console's Deploy uses: `POST /api/v1/workspaces/{workspace}/tasks/{model}/versions` (`{"artifact": "NAME@VERSION", "name": VERSION}`; publishing the same artifact again returns its version and tests it again) and `PUT /api/v1/workspaces/{workspace}/tasks/{model}/production` (`{"version_id": ...}`), in the workspace `GET /api/v1/credentials/current` names.

- `REF`: an artifact (`NAME@VERSION` or `NAME@latest`), a run (id or name: its released artifact), or an artifact name (its latest version).
- `--model NAME`: the model to publish under (default: the artifact's name). It is served as `<org>/<model>` (its production version) and `<org>/<model>/<version>` (one version).
- `--version NAME`: the version's name (default: the artifact's version).
- `--no-promote`: publish and test without sending production traffic to it.
- `--no-wait`: publish (and promote) once; a version serving couldn't test yet reports `status: pending` and exits `0`. Waiting (the default) publishes again while the check is `pending` and promotes again while serving answers `503`, up to `--timeout` seconds (default 900), then exits `1` (`deploy_timeout`).
- On Gradiated Cloud, `grad login` requests training and inference access together. Deploy chat refreshes a separate inference token in memory. Existing training-only logins keep using the one-hour playground key until you run `grad login` again to grant inference access. Explicit API keys and the session-only `/key` override still work.
- `--no-playground`: print the curl and Python snippets immediately without opening the interactive chat playground. In an interactive terminal, ready chat-capable models open a live streaming playground after deployment; press `Esc` to exit and print the copyable usage instructions. Pass global `--non-interactive` (or `GRAD_NON_INTERACTIVE=1`, `--plain`, `--json`, or `CI=1`) to disable all interactive TUIs, playgrounds, and prompts across any `grad` command.
- It deploys decision models and routers the same way. For a `decision_bundle`, the snippets ask the trained questions. For a `router_bundle`, they ask the router's `model` question over its trained candidates (what `router.select()` sends) and use the Python SDK's typed handle, `client.router(MODEL, candidates=Literal[...], fallback=...)`, with the trained candidates and fallback.
- A version the serving runtime rejects exits `5` (`deploy_rejected`). On a self-hosted server it exits `6` (`deploy_unavailable`): grad trains models there but doesn't serve them; download the artifact and serve it with the reference loaders in [ARTIFACT_FORMATS.md](ARTIFACT_FORMATS.md).
- `--json` returns `{model, pinned_model, version, created, status, artifact, call: {model, curl, python}}`; `status` is `production`, `available` (tested, not promoted) or `pending`.

A decision model is called through SystemOne (`POST /v1/systemone`) with its trained questions, which the printed request carries; a router through `client.router(...)`; other formats through `/v1/chat/completions`.

## Opening pages in the web UI

`grad ui` opens the runs page. `grad <resource> view REF` opens one resource's page, resolving `REF` exactly as that group's `get` does (a name several runs share opens the newest and says so; a missing one exits `4` with the same error):

| Command | Page |
| --- | --- |
| `grad runs view RUN` | a managed run (`run_...` or name), or an interactive trainer (`trn_...` or name) |
| `grad datasets view NAME` | the dataset |
| `grad evals view EVAL` | the eval (`eval_...` or name) |
| `grad artifacts view REF` | the artifact (id, `NAME@VERSION` or `NAME@latest`) |
| `grad checkpoints view CKPT` | the checkpoint on the artifacts page (`ckpt_...`, or `RUN@latest` for that run's newest) |

Every group also answers to its singular, so `grad run view support-sft` and `grad runs view support-sft` are the same command (`grad eval view` works too).

Every `view` takes `latest` for the newest one by creation time, from the same workspace its `list` command shows. It asks the server for one item of that list rather than reading all of them:

| Command | Opens |
| --- | --- |
| `grad runs view latest` | the newest managed run or interactive trainer `grad runs list` shows (sample-mode trainers are skipped, as `list` hides them without `--samples`) |
| `grad datasets view latest` | the newest dataset |
| `grad evals view latest` | the newest eval |
| `grad artifacts view latest` | the newest artifact of any name (`NAME@latest` is the newest version of one name) |
| `grad checkpoints view latest` | the newest checkpoint of the newest managed run (`RUN@latest` picks the run) |

When there is nothing to open, `view latest` exits `4` with, for example, `No runs in this workspace yet`; `grad checkpoints view latest` also exits `4` when the newest run has no checkpoints yet. A run's checkpoints are listed by step, so `RUN@latest` and `latest` read that run's checkpoints (a run keeps few) and pick the newest.

`latest` is always the keyword. To open something actually named `latest`, pass its id (`run_...`, `trn_...`, `eval_...`) or, for an artifact, `latest@VERSION`. Datasets have no id form, so a dataset actually named `latest` still opens by name, and `grad datasets view latest` means the newest only when no dataset has that name.

Where it opens depends on the server (`grad whoami` shows its `mode`):

- **Gradiated Cloud:** exactly the `console_url` the server returns: the resource's own (on the run, trainer, dataset, eval, artifact or checkpoint), or, for `grad ui`, the runs page from `GET /v1/whoami`. The CLI builds no console path itself. The console's paths are defined in one place, grad-server's console link helper (`console_path` in `server/rust/src/console.rs`, under `GRAD_CONSOLE_URL`). If the console's routes change, that helper changes and the CLI doesn't. Your browser's console session signs you in; the URL carries no key.
- **Local or self-hosted:** grad's own web UI at the API's base URL, which ships with grad: `/runs`, `/runs/{id}`, `/trainers/{id}`, `/datasets/{name}`, `/evals/{id}`, `/artifacts/{id}` and `/artifacts?checkpoint={id}` (for example `http://127.0.0.1:18787/runs/run_...`). The profile's API key is handed over once in a `#key=` URL fragment, which browsers never send to the server; the page moves it into that tab's `sessionStorage` and clears it from the address bar. The CLI never prints the key.

`--no-open` prints the URL (never with the key) instead of opening a browser, and `--json` prints `{"url": ..., "mode": "cloud" | "self-hosted", "opened": true | false}`. `BROWSER` overrides the browser command.
