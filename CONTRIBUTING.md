# Contributing to grad

Thanks for checking out the repo. Bug reports, fixes, docs improvements, and new cookbook examples are all welcome.

If you're thinking about a bigger change, [open an issue](https://github.com/Gradiated/grad/issues) first so we can talk through the idea before you spend time building it.

All contributions are licensed under the [MIT License](LICENSE).

## Getting set up

You'll need Docker (the server tests and live SDK suites spin up throwaway Postgres and SeaweedFS containers) and the toolchains pinned in [`mise.toml`](mise.toml): Node, pnpm, Python, Go, Rust, Helm, and gitleaks.

With [mise](https://mise.jdx.dev):

```bash
git clone https://github.com/Gradiated/grad && cd grad
mise install
pnpm -C server/api install --frozen-lockfile
```

If you want to run the live SDK, CLI, or Web UI browser tests, also install the reference worker's Python dependencies (`jsonschema`, `pyarrow`, and `duckdb`):

```bash
scripts/install-jsonschema.sh
```

To run the full local stack from your checkout instead of published images, build the CLI (`cargo build --bin grad`) and run:

```bash
target/debug/grad local up --build
target/debug/grad doctor
```

## Repo layout

- `server/api/`: TypeScript control plane (`grad-server`)
- `server/ui/`: React web console
- `server/trainer/`: Python training worker and recipes (`grad-trainer`)
- `server/helm/grad/`: Kubernetes Helm chart
- `sdks/`: Python, TypeScript, Go, and Rust SDKs
- `cli/`: Rust `grad` CLI
- `auth/`: Internal token verification libraries (`auth/typescript` and `auth/rust`)
- `spec/openapi.yaml`: Generated OpenAPI 3.1 contract
- `examples/`: Cookbook scripts (`--dry-run` works offline)

## Running tests

You don't have to run everything locally; just test the parts you changed. CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs the full matrix on pull requests.

The SDK and CLI live tests boot a real stack via [`tests/harness/stack.ts`](tests/harness/stack.ts), which needs Docker, `server/api` dependencies, and `scripts/install-jsonschema.sh`. Set `GRAD_SKIP_LIVE=1` when you just want a fast unit-test loop without Docker.

### Server API

```bash
pnpm -C server/api format:check
pnpm -C server/api check
pnpm -C server/api build
pnpm -C server/api openapi:check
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

### Internal auth libraries

If you touch `auth/`:

```bash
pnpm -C auth/typescript install --frozen-lockfile
pnpm -C auth/typescript vectors:check
pnpm -C auth/typescript check
pnpm -C auth/typescript dist:check
cargo test --locked -p gradiated-auth --all-features
```

`auth/typescript/dist/` is committed for git-dependency consumers, so run `pnpm -C auth/typescript build` if you change `auth/typescript/src/`.

### Helm chart

```bash
helm lint server/helm/grad --strict --set storage.s3Bucket=lint --set secrets.databaseUrl=postgres://grad:x@postgres:5432/grad
```

If you edit Prometheus alert rules, run `tests/helm/alerts.sh`.

### Repo-wide checks

These run in CI:

```bash
scripts/bump-version --check
node scripts/bundle-cli-docs.mjs --check
gitleaks git --no-banner --redact --verbose   # or --staged for a quick pre-commit check
```

A couple of extra local checks (not run in CI) that are handy if you edit docs or cookbook scripts:

```bash
python3 scripts/check-docs-snippets.py --docs README.md --compile   # needs sdks/typescript installed
for f in examples/*.py; do python3 "$f" --dry-run; done             # needs grad-sdk installed
```

## Changing the API and generated files

[`spec/openapi.yaml`](spec/openapi.yaml) is generated from the routes in `server/api`, and the four SDK transport clients are generated from that spec. Don't edit the generated files by hand. After changing API routes or schemas, regenerate them and commit the diff:

```bash
pnpm -C server/api openapi:generate
node scripts/generate-sdks.mjs
```

CI checks both with `pnpm -C server/api openapi:check` and `node scripts/generate-sdks.mjs --check` (and runs `node --test scripts/generate-sdks.test.mjs`).

If you add a new endpoint, you'll usually also want a hand-written method in each SDK and the CLI, plus a wire fixture in `tests/fixtures/wire/` so all four SDKs stay in sync.

A few other generated files to watch out for:

- `scripts/codegen/agent-tools.mjs` picks which public operations go into the shared CLI and MCP catalog (`sdks/rust/src/agent-tools.json`), covered by the same `generate-sdks.mjs` check. Maintainers can export the JSON for the hosted MCP with `node scripts/generate-sdks.mjs --agent-tools`.
- If you add or change Prometheus metrics in `server/api/src/telemetry/metrics.ts`, run `pnpm -C server/api metrics:docs` to update `docs/METRICS.md`.
- If you edit anything under `docs/`, run `node scripts/bundle-cli-docs.mjs` and commit the updated JSON in `cli/docs/`. Maintainers refreshing website articles can pass `--website /path/to/gradiated/product/website/dist/docs`.

## Ground rules

- Keep self-hosting simple. A single-replica self-hosted `grad` setup should only need PostgreSQL and S3-compatible storage (multi-replica API deployments also need Valkey or Redis via `REDIS_URL`). Cloud-only features stay behind the auth, billing, deploy, and traces adapters and should never become a hard dependency.
- Never commit credentials, API keys, or customer data, including in test fixtures.

## Pull requests

- Keep each PR focused on one change, with tests for what you added or fixed.
- We generally use [Conventional Commits](https://www.conventionalcommits.org) (`fix(sdk-go): ...`, `feat(api): ...`, `docs: ...`). Common scopes are `api`, `trainer`, `ui`, `codegen`, `cli`, `helm`, `sdk-python`, `sdk-ts`, `sdk-go`, and `sdk-rust`.
- If your change is something users will notice, add a short bullet under `## Unreleased` in [CHANGELOG.md](CHANGELOG.md).
- Any new or updated GitHub Action in `.github/workflows/` needs to be pinned to a full commit SHA with a version comment (like `uses: actions/checkout@<sha> # v7.0.1`). Running `pinact run` with [pinact](https://github.com/suzuki-shunsuke/pinact) does this for you.

If you're contributing from a fork, CI workflows wait for a maintainer to approve them before running, so don't worry if checks look paused at first. We'll kick them off as soon as we see the PR.

## Releasing

*(Maintainers)*

The published packages (server, trainer, Helm chart, all four SDKs, and the CLI) ship on the same version. To cut a release, say `0.4.0`:

1. Bump the version everywhere and roll `## Unreleased` into the new section in `CHANGELOG.md`:

   ```bash
   scripts/bump-version 0.4.0
   ```

   Clean up the changelog section if needed, open a PR (`chore: release v0.4.0`), and merge it into `main`.

2. Run the [Release workflow](.github/workflows/release.yml) on `main` with that version, from the Actions tab or:

   ```bash
   gh workflow run release.yml --ref main -f version=0.4.0
   ```

   It releases the commit `main` is at when you start it, so start it once the release PR is the latest commit (or you're happy to ship what landed after it).

3. The run starts right away with no manual approval step, so only start one you mean to ship. It checks that all version fields on `main` match the version you gave, builds the Python distributions and CLI binaries, tags the commit `v0.4.0`, and publishes:

   - `grad-sdk` to PyPI and `@gradiated/grad` to npm (Trusted Publishing)
   - `grad-sdk`, then `grad-cli`, to crates.io (Trusted Publishing)
   - the Go module by tagging `sdks/go/v0.4.0`
   - `docker.io/gradiated/grad-server` and `docker.io/gradiated/grad-trainer` (`0.4.0` for CPU, `0.4.0-gpu` for CUDA), mirrored to `ghcr.io/gradiated/`, with SBOM and provenance attestations via [`.github/workflows/images.yml`](.github/workflows/images.yml) (pushes to `main` also publish `main` / `sha-<7>` and sync Docker Hub overviews from `deploy/dockerhub/`)
   - the Helm chart to `oci://ghcr.io/gradiated/charts/grad`
   - the GitHub Release (with changelog notes, CLI archives, Python packages, Helm chart, and `sha256sums.txt`) and `Formula/grad.rb` in [Gradiated/homebrew-tap](https://github.com/Gradiated/homebrew-tap)

A prerelease suffix (like `0.4.0-rc.1`) doesn't move the Docker `latest` tag and marks the GitHub Release as a prerelease. On npm, `0.x` prereleases still use the `latest` dist-tag; from `1.0` onward they go to `next`.

The registry jobs (PyPI, npm, crates.io, Go) don't block each other or the GitHub Release and Homebrew jobs. If one registry rejects an upload, fix the cause and re-run just the failed job. Registries won't accept the same version twice, so if a published release is broken, cut a new patch version instead of moving the tag. A new run refuses a version that already has a `v0.4.0` or `sdks/go/v0.4.0` tag, so finish a release that failed part-way with **Re-run failed jobs** on its run, not by starting it again or re-running all jobs. If a run failed before it published anything and the fix had to land on `main`, an admin can delete those tags and start it again.

Don't push `v*` or `sdks/go/v*` tags by hand. Tags trigger nothing, and the workflow creates both.

### What keeps a release to reviewed code

Only code that was reviewed and merged into `main` can publish. That holds because of settings outside the workflow files, which a branch or tag can't change:

- The publishing jobs run in the `release` environment, and the image builds in the `images` environment. Both environments only admit runs of the `main` branch (**Settings → Environments → Deployment branches and tags**: selected branches and tags, the branch `main` and nothing else). A copy of a workflow on another branch or tag can say anything, but GitHub won't start its jobs in these environments, so it gets neither their secrets nor an identity the registries accept.
- PyPI, npm and crates.io use Trusted Publishing with no stored tokens. Each trusted publisher names the repository `Gradiated/grad`, the workflow `release.yml` and the environment `release`. The environment name is the part that matters: without it a registry would accept `release.yml` from any branch.
- Secrets live in those environments, never in the repository's own secrets, which every workflow on every branch can read: `HOMEBREW_TAP_DEPLOY_KEY` (and `RELEASE_TAG_DEPLOY_KEY`, if a tag ruleset is in place) in `release`, and `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` in `images`.
- A tag ruleset stops anyone but the release workflow's deploy key and admins from creating, moving or deleting `v*` and `sdks/go/v*` tags. Go modules are published by the tag alone, so this is what protects `sdks/go`.

When you change `release.yml` or `images.yml`, keep every job that publishes in its environment. `node --test scripts/release-workflows.test.mjs` (run in CI) checks that, but it runs from the branch it checks, so the settings above are what actually enforce it. Two things they don't cover: anyone with write access can still push to `ghcr.io/gradiated/*` and create or edit GitHub Releases from a workflow on any branch, because those use the repository's own Actions token. Docker Hub is the primary registry, and every published image, npm package and PyPI file carries a provenance attestation naming the workflow and ref that built it.
