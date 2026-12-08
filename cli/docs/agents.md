# Automate Grad

- Use `grad --help` to discover commands and `grad runs examples --help` to inspect arguments, defaults and choices.
- Use `grad docs list --json` to discover offline articles and `grad docs search resume checkpoint --json` to find sections. Pass a result’s `topic` and `line` to `grad docs show TOPIC --section LINE --json` to read its Markdown in `data.markdown`.
- Use `--json` for one response envelope. Read successful `data` on stdout and failed `error` on stderr. Inspect the exit code and the error's `code` and `request_id` when present.
- Use `--progress-jsonl` on `grad runs watch` or `grad train --wait` to consume progress incrementally. A watch timeout or interrupt leaves the run on the server.
- Prefer native Grad commands for routine CLI use, including scripts. For example, run `grad runs examples RUN_ID --fold report --limit 10 --json`.
- Use `grad tools` when you need to reuse MCP tool names and JSON arguments. Calls go directly to the configured Grad API with the CLI's credentials.
- Use `grad tools list --json` to discover the shared MCP operations. `grad tools describe TOOL --json` includes the input schema, read/write hints and a native CLI equivalent where available.
- Use `grad tools call TOOL --input FILE` for the same JSON arguments as MCP. Use `--input -` for stdin, or omit it for an empty object. JSON is the default output. `--format table` and `--format csv` print the returned page. JSON also includes totals, status and cursors.
- In a paginated call, pass `next_cursor` back as `cursor` with the same filters. Stop when it is null or absent. Use `tail_cursor` to poll for new metrics or events.
- Use stable IDs in automation. For a write that supports `idempotency_key`, persist a key per intended operation and reuse it with the same input after a timeout.
- Use `grad docs auth` for a headless credential and `grad whoami --json` to check the selected server and workspace before writing.
