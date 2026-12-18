# Anonymous CLI Telemetry

`grad` collects minimal, anonymous usage telemetry to help improve the CLI and quickstart experience.

## Opting out

You can disable telemetry at any time using any of these controls:

```bash
grad telemetry disable
```

Or via environment variables:

```bash
export DO_NOT_TRACK=1
# or
export GRAD_TELEMETRY_DISABLED=1
```

Check your current status (and anonymous install ID) with:

```bash
grad telemetry status
```

To inspect the exact JSON payload `grad` sends on each command, set:

```bash
export GRAD_TELEMETRY_DEBUG=1
```

## What is collected

Each CLI invocation sends a single `cli_command` event to `https://api.gradiated.com/api/v1/cli/telemetry`:

```json
{
  "install_id": "550e8400-e29b-41d4-a716-446655440000",
  "event_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
  "event": "cli_command",
  "properties": {
    "command": "train",
    "command_group": "train",
    "cli_version": "0.3.0",
    "os": "macos",
    "arch": "aarch64",
    "install_method": "homebrew",
    "target_mode": "cloud",
    "is_ci": false,
    "is_tty": true,
    "is_first_run": false,
    "output_format": "human",
    "duration_ms": 1420,
    "exit_code": 0,
    "outcome": "ok",
    "error_kind": null,
    "recipe": "router",
    "wait": true,
    "has_max_cost": true
  }
}
```

- **`install_id`**: a random UUIDv4 generated locally on first run and stored in `$XDG_CONFIG_HOME/gradiated/telemetry.json` (default `~/.config/gradiated/telemetry.json`). It is never linked to a Gradiated account or person profile.
- **Core properties**: canonical command name, command group, CLI version, OS, CPU architecture, install method (`homebrew`, `cargo`, `binary`, `unknown`), coarse target mode (`cloud`, `self_hosted`, `local`, `none`), CI/TTY/first-run booleans, output format (`human` or `json`), duration, exit code, outcome (`ok`, `error`, `interrupted`), and coarse error category.
- **Optional command-specific properties**: strict allowlisted enums and booleans only (`auth_method` on `login`, `recipe`/`wait`/`has_max_cost`/`has_trainfile` on `train` and `runs`, `format` on `import`/`datasets`/`artifacts`, `provider` on `integrations`/`sources`/`datasets import hf`/`artifacts import`, `local_detach`/`local_build`/`local_dev_models`/`local_gpu` on `local up`, and `eval_mode` on `eval`/`evals`).

### Explicit CLI feedback (`cli_feedback`)

When a human or coding agent runs `grad feedback` (or `grad tools call grad_feedback`), the CLI sends a single explicit `cli_feedback` event to the same `/api/v1/cli/telemetry` endpoint with the submitted `category`, `message`, optional `title`, `expected`, `repro`, `rating`, `actor` (`human` / `agent` / `unknown`), `agent_name`, allowlisted `related_command`, `issue_requested` / `issue_created`, and the same anonymous CLI environment fields (no IP address, no person profile, no login required; known API keys and tokens are redacted client-side).

Disabling telemetry (`grad telemetry disable`, `DO_NOT_TRACK=1`, or `GRAD_TELEMETRY_DISABLED=1`) disables `grad feedback` and all interactive feedback prompts. You can also silence interactive prompts alone with `GRAD_NO_FEEDBACK_PROMPT=1`.

## What is never collected

Automatic `cli_command` telemetry never collects:

- IP addresses (never sent by the CLI, and discarded at ingestion without creating person profiles)
- User accounts, emails, organization/workspace IDs, API keys, or OAuth tokens
- File paths, dataset names, model names, custom server URLs, prompts, or raw CLI arguments
- Error messages or stack traces

Explicit `grad feedback` submissions are opt-in per invocation and send only the feedback fields you submit (with known API keys and tokens redacted client-side) plus the anonymous CLI environment fields above — never IP addresses, accounts, or auth tokens.

## Performance & offline behavior

- On the first interactive terminal run, `grad` prints a one-time notice to `stderr` and does not send an event on that invocation, so you can opt out before any telemetry is sent. Non-interactive, `--json`, and `--plain` runs do not print the notice and do not send telemetry until the notice has been shown interactively or you run `grad telemetry enable`.
- Explicit opt-out (`grad telemetry disable`) writes a dedicated `$XDG_CONFIG_HOME/gradiated/telemetry.disabled` sentinel file that automatic telemetry updates never modify.
- Offline-only utility commands (`grad completion`, `grad docs`, and `grad telemetry disable`) do not emit telemetry.
- Telemetry delivery runs in a detached background process (`5s` HTTP timeout) so the CLI exits immediately without waiting on DNS or network I/O, and all network or server errors are ignored silently.
