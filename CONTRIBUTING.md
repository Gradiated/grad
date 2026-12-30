# Contributing to grad

Thanks for checking out the repo. We welcome ideas, bug reports, docs improvements, and feature requests via [GitHub issues](https://github.com/Gradiated/grad/issues).

We prefer an issue over a pull request as it's easier to review and discuss before anyone spends time writing code. If you do submit a PR (for example for a small fix or after discussing an issue), see the setup and guidelines below.

All contributions are licensed under the [MIT License](LICENSE).

## Getting set up

Use the toolchains pinned in [`mise.toml`](mise.toml). The CLI and server build with Rust. Node and pnpm build the web UI and TypeScript SDK and run SDK generation. Live integration tests use Docker for disposable PostgreSQL, Valkey and SeaweedFS instances.

With [mise](https://mise.jdx.dev) (make sure `mise` is activated in your shell, or prefix commands with `mise exec --`):

```bash
git clone https://github.com/Gradiated/grad && cd grad
mise install
pnpm -C server/ui install --frozen-lockfile
pnpm -C server/ui exec vite build
# Separate builds keep the CLI's JSON parsing features out of the server.
cargo build --locked -p grad-cli --bin grad
cargo build --locked -p grad-server -p grad-test-stack --bin grad-server --bin grad-test-stack
```

If you want to run the live SDK, CLI, or Web UI browser tests, also install the reference worker's Python dependencies (`jsonschema`, `pyarrow`, and `duckdb`) using the mise-managed Python:

```bash
mise exec -- scripts/install-jsonschema.sh
```

Open the local workspace.

```bash
target/debug/grad --profile local ui --no-open
export GRADIATED_PROFILE=local   # only needed if you already have a Cloud profile
target/debug/grad doctor
```

Use `target/debug/grad ui --stop` to stop it. The SQLite workspace registers `test/tiny-qwen3` and `test/tiny-bert` for fast CPU runs without a GPU.

## Repo layout

- `server/rust/` and `server/store/` contain the Rust API, worker protocol, and PostgreSQL store.
- `server/api/` contains the SQL migrations and server image definition.
- `server/ui/`: React web console
- `server/trainer/`: Python training worker and recipes (`grad-trainer`)
- `server/helm/grad/`: Kubernetes Helm chart
- `sdks/`: Python, TypeScript, Go, and Rust SDKs
- `cli/`: Rust `grad` CLI
- `auth/`: Rust token verification library
- `spec/openapi.yaml`: Canonical OpenAPI 3.1 contract
- `examples/`: Cookbook scripts (`--dry-run` works offline)

## Running tests

You don't have to run everything locally; just test the parts you changed. CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs the full matrix on pull requests.

The SDK and CLI live tests boot a real stack via the [Rust test harness](tests/harness), which needs Docker, the debug binaries built above and `scripts/install-jsonschema.sh`. Set `GRAD_SKIP_LIVE=1` when you just want a fast unit-test loop without Docker.

### Server API

```bash
cargo fmt --check -p grad-core -p grad-store -p grad-server -p grad-test-stack
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked -p grad-core -p grad-store -p grad-server -p grad-test-stack
cargo run --locked -p grad-server --example record-schema -- --check
```

Set `GRAD_TEST_DATABASE_URL` to a disposable local PostgreSQL database and `GRAD_TEST_REDIS_URL` to a test Valkey URL for the database-backed tests. Run `GRAD_BIN=target/debug/grad tests/native/smoke.sh` as a regular user to exercise the native lifecycle with an isolated home directory.

To test presigned uploads against a disposable SeaweedFS bucket after building the server, run the following from the repository root with the Python SDK dependencies installed. The test checks the checksum and length, retries a valid PUT and imports the uploaded dataset through the worker.

```bash
PYTHONPATH=sdks/python:sdks/python/tests python3 -m unittest test_live.SelfHostedLiveTests.test_presigned_put_binds_length_and_checksum
```

### Web UI

```bash
pnpm -C server/ui install --frozen-lockfile
pnpm -C server/ui check
pnpm -C server/ui exec vite build
pnpm -C server/ui build-storybook
```

To run the Playwright browser tests as well:

```bash
pnpm -C server/ui exec playwright install --with-deps --only-shell chromium
pnpm -C server/ui e2e
```

### Trainer (Python, CPU torch)

```bash
python3 -m venv .venv-trainer
.venv-trainer/bin/pip install --require-hashes --no-deps -r server/trainer/requirements-cpu.lock
.venv-trainer/bin/pip install -r server/trainer/requirements-dev.txt
(cd server/trainer && PYTHONPATH=. ../../.venv-trainer/bin/python -m unittest discover -s tests)
```

Once `.venv-trainer` is set up, export an absolute path from the repo root (`export GRAD_TRAINER_PYTHON="$PWD/.venv-trainer/bin/python"`) to run the torch-backed live tests in the SDKs and CLI too.

### SDKs and CLI

```bash
# Python SDK
pip install -e "sdks/python[dev]"
python3 -m unittest discover -s sdks/python/tests
(cd sdks/python && mypy)

# TypeScript SDK
pnpm -C sdks/typescript install --frozen-lockfile
pnpm -C sdks/typescript check
pnpm -C sdks/typescript test:live

# Go SDK
(cd sdks/go && gofmt -l . && go vet ./... && go test ./...)

# Rust SDK, CLI, and gradiated-auth
cargo fmt --check --package grad-cli --package gradiated-auth
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
```

### Internal auth

```bash
cargo test --locked -p gradiated-auth --all-features
```

### Helm chart

```bash
helm lint server/helm/grad --strict --set storage.s3Bucket=lint --set secrets.databaseUrl=postgres://grad:x@postgres:5432/grad
```

If you edit Prometheus alert rules, run `tests/helm/alerts.sh`.

### Repo-wide checks

These run in CI:

```bash
scripts/bump-version --check
cargo run --locked -p grad-cli --example bundle-docs -- --check
gitleaks git --no-banner --redact --verbose   # or --staged for a quick pre-commit check
```

A couple of extra local checks (not run in CI) that are handy if you edit docs or cookbook scripts:

```bash
python3 scripts/check-docs-snippets.py --docs README.md --compile   # needs sdks/typescript installed
for f in examples/*.py; do python3 "$f" --dry-run; done             # needs grad-sdk installed
```

## Changing the API and generated files

Edit [`spec/openapi.yaml`](spec/openapi.yaml) alongside the Rust routes. The server embeds this document and checks its operations against the router. Regenerate the shared record schema and the four SDK transports, then commit the diff.

```bash
cargo run --locked -p grad-server --example record-schema
pnpm -C sdks/typescript install --frozen-lockfile
node scripts/generate-sdks.mjs
```

CI passes `--check` to both generators and runs `node --test scripts/generate-sdks.test.mjs`.

If you add a new endpoint, you'll usually also want a hand-written method in each SDK and the CLI, plus a wire fixture in `tests/fixtures/wire/` so all four SDKs stay in sync.

A few other generated files to watch out for:

- `scripts/codegen/agent-tools.mjs` picks which public operations go into the shared CLI and MCP catalog (`sdks/rust/src/agent-tools.json`), covered by the same `generate-sdks.mjs` check. Maintainers can export the JSON for the hosted MCP with `node scripts/generate-sdks.mjs --agent-tools`.
- If you add or change Prometheus metrics in `server/rust/src/metrics.rs`, update `docs/METRICS.md`.
- `server/rust/tests/metrics.rs` checks that the PromQL of the chart's alerts (`server/helm/grad/templates/prometheusrule.yaml`), its KEDA queries (`keda-scaledobject.yaml`) and the dashboard (`deploy/grafana/grad.json`) reads only `grad_` series that grad-server exports. It renders the chart with `helm template`, as `tests/helm/alerts.sh` does, and scrapes a test server with Cloud billing on, which writes every family except the Valkey ones (`grad_valkey_up`, `grad_redis_probe_*`). Before an alert or panel reads those, make the check scrape a Valkey-backed server too; a `NOT_EXPORTED` entry for one would never come off the list. It skips the workers' `grad_trainer_*`. Like the other database-backed tests, it runs only with `GRAD_TEST_DATABASE_URL` set, and then needs `helm` (pinned in `mise.toml`). When it fails, it names each missing metric and the alert, template or panel that reads it:
  - If you renamed or dropped the metric, export it again under its old name, or update the alert or panel in the same PR.
  - If a family can have no samples (like `grad_sources_paused` with no sources), write its `# TYPE` line on every scrape, and list it in the test's `MAY_LACK_SAMPLES` if the test server has none. Any other `# TYPE` line without samples fails the test. A histogram or summary counts only by its samples, because Prometheus stores only its suffixed series (`_bucket`, `_sum`, `_count`, and a summary's quantiles): write them at 0, as `grad_job_duration_seconds` does, or exercise the family in the test.
  - If the metric isn't exported yet, add each series that's read (such as its `_bucket`) to `NOT_EXPORTED` in the test, with the issue that restores it or the reason it's missing. That doesn't excuse a KEDA query: its `or vector(0)` would scale on zero, so a series a KEDA query reads needs real samples, both with Cloud billing on and with it off (the default). The test also fails when a listed metric is exported, or when nothing reads it, so take it off the list then.
  - Each query is parsed as PromQL (the `promql-parser` crate), as Grafana's `mimirtool analyze` does: Grafana's interval variables (`$__rate_interval` and so on) get stand-in durations first, and dashboard variables read their query (`label_values(query, label)`, `query_result(query)`). A selector reads the series its metric or `__name__="…"` names, Prometheus 3's quoted names included. The test fails on a query that won't parse (which catches any other Grafana variable), a selector that names no series (`{job="x"}`), a `__name__` regex (anything but a plain name could match a grad series or one recorded from it), a variable in a series name, a `metrics(…)` variable, and a recorded series (any name with a `:`, like `job:grad_x:rate5m`), which depends on rules the check can't see.
  - The check doesn't cover label names, or metric names in alert summaries and descriptions. It fails if the PrometheusRule it renders has a recording rule, because a recorded series exists only where the rules are installed (a KEDA-only install has none). Extend the check before adding one, including one behind a values flag or in another template, which the test doesn't render.
- If you edit anything under `docs/`, run `cargo run --locked -p grad-cli --example bundle-docs` and commit the updated JSON in `cli/docs/`. Maintainers refreshing website articles can pass `-- --website /path/to/gradiated/product/website/dist/docs`.

## Ground rules

- Keep self-hosting simple. A single-replica self-hosted `grad` setup should only need PostgreSQL and S3-compatible storage (multi-replica API deployments also need Valkey or Redis via `REDIS_URL`). Cloud-only features stay behind the auth, billing, deploy, and traces adapters and should never become a hard dependency.
- Never commit credentials, API keys, or customer data, including in test fixtures.

## Pull requests

We prefer [opening an issue](https://github.com/Gradiated/grad/issues) over a pull request for most ideas and changes, as issues are easier to review. If you are submitting a PR:

- Keep each PR focused on one change, with tests for what you added or fixed.
- We generally use [Conventional Commits](https://www.conventionalcommits.org) (`fix(sdk-go): ...`, `feat(api): ...`, `docs: ...`). Common scopes are `api`, `trainer`, `ui`, `codegen`, `cli`, `helm`, `sdk-python`, `sdk-ts`, `sdk-go`, and `sdk-rust`.
- Write a short, user-facing PR title. Describe the user impact in the PR body. The changelog editor uses the title and description. Reserve `## Unreleased` for extra context such as migration instructions.
- Any new or updated GitHub Action in `.github/workflows/` needs to be pinned to a full commit SHA with a version comment (like `uses: actions/checkout@<sha> # v7.0.1`). Running `pinact run` with [pinact](https://github.com/suzuki-shunsuke/pinact) does this for you.

If you're contributing from a fork, CI workflows wait for a maintainer to approve them before running, so don't worry if checks look paused at first. We'll kick them off as soon as we see the PR.

## Releasing

*(Maintainers)*

The published packages (server, trainer, Helm chart, all four SDKs, and the CLI) ship on the same version. [Draft release](https://github.com/Gradiated/grad/actions/workflows/draft-release.yml) prepares one release PR at 09:00 UTC daily when there are changes. Maintainers can also run it on `main` at any time.

| Label at merge | Effect |
| --- | --- |
| None | Include in the next daily patch. |
| `patch` | Prepare a patch immediately. |
| `minor` | Prepare a minor immediately, even if a patch is pending. |
| `skip-release` | Omit this PR from the notes and version calculation, even with other labels. Its code still ships. |

Each push to `main` refreshes an open release PR. The bot rebuilds `automation/next-release` from `main`, so put corrections in the original PR title, its description or on `main` and rerun Draft release. Release Drafter runs in dry-run mode so the existing publisher can attach assets and create the GitHub Release. If the previous version is still publishing, drafting retries when Release completes, including daily and manual requests made while waiting. A version mismatch fails scheduled and manual runs so a stalled release is visible. Check the previous tag and publisher before retrying. An empty batch closes the pending bot PR.

The editor uses the Internal AI Gateway to group related merged PRs and explain the impact on users. It runs with read-only repository access. The workflow verifies each included PR appears exactly once, builds the links itself, and inserts the result in `CHANGELOG.md` alongside any hand-written Unreleased notes. The release PR and GitHub Release use that same section. If editing fails, the release PR uses linked titles and shows a warning. Include exact migration steps in the source PR or in Unreleased.

Under Settings → Actions → General, keep **Allow GitHub Actions to create and approve pull requests** enabled. The bot dispatches AI review on `main` directly, so the release does not wait for a maintainer to start PR workflows. Once `gradiated-review[bot]` approves the current head, the workflow regenerates the version changes from `main`, checks that only the changelog differs from that result and verifies the notes. It then squash-merges through the normal branch rules, tags the merged commit and dispatches Release. The bot starts the usual main image builds and CI after dispatching Release. Publication does not wait on a second full CI run or a human merge.

If approval is blocked, fix the findings and rerun Draft release. If an approved release failed to merge, resolve outstanding threads and rerun the failed publish job directly. Draft release does not request a second approval on an unchanged head. If another change reached `main` during the merge, the tree comparison stops publication. Inspect intervening changes and correct the version or notes before tagging manually. If the merge succeeded but tagging failed, rerun the publish job. It verifies the recorded squash commit against the approved tree before resuming. If dispatch alone fails, run `gh workflow run release.yml --ref v0.4.0` with the actual tag. Never move a published tag.

### CLI packages

For stable releases, `scripts/cli-packages/build.py` verifies the four CLI archives and builds the npm packages, platform wheels and Nix manifest from their contents. The release includes the npm launcher with versioned GitHub dependencies and an HTML index with hashed wheel links. The website redirects `/grad-cli.tgz` and `/uv/` to these assets on the latest release. To run once, use `uvx --no-index -f https://gradiated.com/uv/ grad-cli --version` or `nix run github:Gradiated/grad/nix -- --version`.

The `nix` branch contains only the generated flake and release metadata. Edit the flake and its lock in `scripts/cli-packages/nix/` on main. The release job updates the distribution branch after GitHub publishes the archives.

Registry publishing is independent of the direct downloads. Use the `release.yml` workflow and `release` environment for trusted publishing. Enable the repository variable `GRAD_CLI_PYPI=true` after registering the PyPI publisher for `grad-cli`. Enable `GRAD_CLI_NPM=true` after bootstrapping the four `@gradiated/cli-{linux,darwin}-{x64,arm64}` packages and then `@gradiated/cli` from the `grad-distributions` artifact's `tarballs/` directory and configuring their npm publishers.

### Manual releases

Keep major versions, prereleases and first-time crate publication manual. A prerelease on `main` deliberately pauses automatic drafts until you publish its stable version manually. This prevents a daily job from promoting an RC or bumping from an older stable release. Close any pending bot PR and coordinate the cut before merging more changes. For example, to cut `0.4.0` manually:

1. Bump the version everywhere and roll `## Unreleased` into the new section in `CHANGELOG.md`:

   ```bash
   scripts/bump-version 0.4.0
   ```

   Write the user-facing changes and migration steps in the new section, including links to the relevant PRs. Verify the section is nonempty with `scripts/bump-version --notes 0.4.0`, open a PR (`chore: release v0.4.0`), and merge it into `main`.

2. For a crate's first release, publish it before tagging. Use a fresh Linux clone with LF line endings (`git clone -c core.autocrlf=false https://github.com/Gradiated/grad.git`) at the exact merged commit you will tag. Use the Rust toolchain pinned in `mise.toml`. Before copying any files, check that `git status --porcelain` is empty. Then copy the root `LICENSE` into the crate directory, as in the release workflow.

   Run `cargo publish --locked --allow-dirty -p <crate> --dry-run` and inspect the generated `.crate`. Cargo 1.97.1 writes the dry-run archive under `target/package/tmp-crate/`. Then repeat without `--dry-run` using a temporary `publish-new` token. Wait for the version to appear in the crates.io index before tagging. The release job verifies the checksum of each already published crate against the tagged source. Configure Trusted Publishing for subsequent versions.

3. Fetch `main`, then tag the commit that landed for the release PR and push the tag:

   ```bash
   git fetch origin main
   git tag -a v0.4.0 <release-commit-sha> -m v0.4.0 && git push origin v0.4.0
   ```

4. Pushing a `v*` tag triggers [`.github/workflows/release.yml`](.github/workflows/release.yml) right away with no manual approval step, so only push a tag you mean to ship. It checks that the commit is on `main` and all version fields match, builds the Python distributions and CLI binaries, and publishes:

   - `grad-sdk` to PyPI and `@gradiated/grad` to npm (Trusted Publishing)
   - `grad-sdk`, `grad-core`, `grad-runtime`, then `grad-cli` to crates.io (Trusted Publishing)
   - the Go module by tagging `sdks/go/v0.4.0`
   - `docker.io/gradiated/grad-server` and `docker.io/gradiated/grad-trainer` (`0.4.0` for CPU, `0.4.0-gpu` for CUDA), mirrored to `ghcr.io/gradiated/`, with SBOM and provenance attestations via [`.github/workflows/images.yml`](.github/workflows/images.yml) (pushes to `main` also publish `main` / `sha-<7>` and sync Docker Hub overviews from `deploy/dockerhub/`)
   - the Helm chart to `oci://registry-1.docker.io/gradiated/grad` (public, via [`.github/workflows/chart.yml`](.github/workflows/chart.yml); to publish an existing tag's chart again, run Helm chart on `main` with that `tag`)
   - the GitHub Release (with changelog notes, CLI archives, Python packages, Helm chart, and `sha256sums.txt`) and `Formula/grad.rb` in [Gradiated/homebrew-tap](https://github.com/Gradiated/homebrew-tap)

A prerelease suffix (like `0.4.0-rc.1`) doesn't move the Docker `latest` tag and marks the GitHub Release as a prerelease. On npm, `0.x` prereleases still use the `latest` dist-tag; from `1.0` onward they go to `next`.

The Images workflow compiles the ARM64 server layers on a native runner before publishing the multi-platform image. If an older release timed out compiling the server under emulation, run Images on `main` with `cache_release` set to the merged tag (for example `v0.5.0`). This only populates the legacy server build cache. Once it succeeds, rerun the failed release jobs on the original tag.

The registry jobs (PyPI, npm, crates.io, Go) don't block each other or the GitHub Release and Homebrew jobs. If one registry rejects an upload, fix the cause and re-run just the failed job. Registries won't accept the same version twice, so if a published release is broken, cut a new patch version instead of moving the tag.
