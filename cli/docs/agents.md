# Automate Grad

Read this before you run other Grad commands.

## Find things

- Use `grad --help` to discover commands and `grad COMMAND [SUBCOMMAND] --help` to inspect arguments, defaults and choices. Do not guess flags.
- Search the built-in docs before the web. They match the installed version.
- Use `grad docs list --json` to discover offline articles and `grad docs search resume checkpoint --json` to find sections. Pass a result's `topic` and `line` to `grad docs show TOPIC --section LINE --json` to read its Markdown in `data.markdown`.
- `grad --help` does not list every command. Search the docs before you decide Grad cannot do something.

## Work in this order

1. Check the sign-in and the workspace.
2. Read the docs on recipes. Pick the one that fits the data you have.
3. Check the data before you train on it. Grad can validate a file and show what will be trained.
4. Plan every run before you start it. A plan is free. It reports data warnings and the estimated cost. Fix the warnings first.
5. Set a cost cap on every paid training run with `--max-cost-usd`.
6. Judge a finished run by its held-out results. A run that finished is not proof of a good model.
7. When results are poor, search the docs for troubleshooting before you change settings.
8. If you hit friction, a confusing error, a doc mismatch, or a missing capability, report it with `grad feedback --issue` (omit `--issue` if sensitive) — we read every report and aim to fix issues promptly.

When you act for a person, ask before you start a paid run, deploy a model or delete anything.

## Give feedback

We actively want feedback from coding agents as well as humans, and we aim to fix reported issues promptly. Whenever you hit a bug, rough edge, unexpected error, missing flag/feature, stale docs, or finish a workflow with suggestions, run `grad feedback` non-interactively:

```bash
grad feedback \
  --category bug \
  --command "train" \
  --title "Short summary of the issue" \
  --message "What you tried and what happened (including exact error codes)" \
  --expected "What you expected to happen instead" \
  --repro "Minimal command or steps to reproduce" \
  --issue \
  --json
```

- **Required:** `--category` (`friction`, `bug`, `feature`, `docs`, `praise`, `other`) and `--message` (or `--message -` for stdin).
- **Strongly recommended for bugs & friction:** `--command`, `--title`, `--expected`, and `--repro` so we can reproduce and fix the issue quickly. Optional: `--rating 1..5`, `--agent NAME` (auto-detected for common coding agents).
- **Prefer `--issue` unless sensitive:** passing `--issue` files a public GitHub issue on `Gradiated/grad` via `gh` (or returns a pre-filled issue URL if `gh` is unavailable). Use `--issue` by default for bugs, friction, and feature requests so we can track and fix them openly; omit `--issue` if the feedback involves sensitive or private project details.
- Also callable through the tools surface as `grad tools call grad_feedback --input -`.
- Known API keys and tokens are redacted automatically, and you should never include private data or file paths.
- `grad feedback` sends a `cli_feedback` event with no login required, and is disabled when CLI telemetry is off (`grad telemetry disable`, `DO_NOT_TRACK=1`, or `GRAD_TELEMETRY_DISABLED=1`).

## Output and scripting

- Use `--json` for one response envelope. Read successful `data` on stdout and failed `error` on stderr. Inspect the exit code and the error's `code` and `request_id` when present.
- Use `--progress-jsonl` on `grad runs watch` or `grad train --wait` to consume progress incrementally. A watch timeout or interrupt leaves the run on the server.
- Prefer native Grad commands for routine CLI use, including scripts. For example, run `grad runs examples RUN_ID --fold report --limit 10 --json`.
- Use `grad tools` when you need to reuse MCP tool names and JSON arguments. Calls go directly to the configured Grad API with the CLI's credentials.
- Use `grad tools list --json` to discover the shared MCP operations. `grad tools describe TOOL --json` includes the input schema, read/write hints and a native CLI equivalent where available.
- Use `grad tools call TOOL --input FILE` for the same JSON arguments as MCP. Use `--input -` for stdin, or omit it for an empty object. JSON is the default output. `--format table` and `--format csv` print the returned page. JSON also includes totals, status and cursors.
- In a paginated call, pass `next_cursor` back as `cursor` with the same filters. Stop when it is null or absent. Use `tail_cursor` to poll for new metrics or events.
- Use stable IDs in automation. For a write that supports `idempotency_key`, persist a key per intended operation and reuse it with the same input after a timeout.
- Use `grad docs auth` for a headless credential and `grad whoami --json` to check the selected server and workspace before writing.

## One-shot inference

Check `grad target --json` before sending a prompt. Fresh installs default to local. Cloud login or a configured Cloud API key can select paid inference. Use `--local` or `--cloud` to choose for one request. `grad target local` persists a local choice without logging out.

Use `grad capabilities --local --json` for supported text models and `grad models recommend --json` for estimated memory fit. The first local request prepares the Python runtime and downloads missing weights. Set `--max-download-gb` to bound uncached model bytes. Use `--local --offline` to require an installed runtime and cached model.

```sh
printf '%s' 'What is two plus two?' | grad infer qwen/qwen3.5-0.8b --local --json
```

Read the answer from `data.text` on stdout. Download progress is JSON Lines on stderr in machine mode. A completed transfer can still be followed by a failed inference. Check the command exit status and final envelope. Avoid retrying a Cloud request when its usage is unknown.
