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

When you act for a person, ask before you start a paid run, deploy a model or delete anything.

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
