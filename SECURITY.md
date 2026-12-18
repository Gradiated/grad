# Security policy

## Reporting a vulnerability

Please don't open a public issue for a security problem. Report it privately through GitHub
instead: go to the [Security tab](https://github.com/Gradiated/grad/security) and click
**Report a vulnerability**, or open
[a new advisory](https://github.com/Gradiated/grad/security/advisories/new) directly. Only the
maintainers can see it.

A good report says what is affected (server, trainer, an SDK, the CLI, the Helm chart or a
published image), the version or commit, how to reproduce it, and what an attacker gains.

We'll acknowledge the report within three working days, keep you posted while we fix it, and
credit you in the advisory unless you'd rather stay anonymous. Please give us a reasonable
window to ship a fix before you disclose it publicly.

## Supported versions

`grad` is pre-1.0. Security fixes go into the latest release only; upgrade to get them.

## Scope

In scope: everything in this repository and the artifacts we publish from it (`grad-sdk` on
PyPI and crates.io, `@gradiated/grad` on npm, `grad-cli`, the Go module, the
`docker.io/gradiated/*` images and their `ghcr.io/gradiated/*` mirror, and the Helm chart
`docker.io/gradiated/grad`).

The hosted Gradiated Cloud service runs this code too, so a vulnerability here usually affects
it as well. Report it the same way. Please don't test against other people's data or run load
or denial-of-service tests against the hosted service.

## Security controls

- **Authentication & worker isolation:** Workspace API keys are hashed (SHA-256) and scoped by role; trainer workers authenticate with per-pool Kubernetes projected ServiceAccount tokens (`TokenReview`, audience `grad`), per-pool static keys, or short-lived lease tokens bound to job kinds. GPU `train`/`trainer` workers never receive source or Hugging Face credentials (a train job gets only its own loggers' keys).
- **Credential protection & log scrubbing:** Integration credentials are write-only and encrypted at rest (`GRAD_SECRETS_KEY` or AWS KMS envelope encryption; on Gradiated Cloud, in the main API), and are sent only to their integration's host. Structured logs and outbound trainer error/event payloads scrub credential-shaped strings (Bearer/Basic headers, API/lease keys, AWS keys, S3 presigned URL signatures, URL userinfo).
- **Safe model & artifact loading:** All Hugging Face and vLLM model loaders enforce `trust_remote_code=False`, optimizer checkpoint restore uses `torch.load(..., weights_only=True)`, and model/adapter weights use `safetensors` (pickle weight uploads are refused). Tar extraction rejects path traversal, links, sparse/special files, duplicate entries, and oversized manifests or uncompressed streams.
- **Isolated vLLM sampling & media guards:** The colocated vLLM sampler runs in a dedicated child subprocess with credentials scrubbed from its environment, bounded length-prefixed `AF_UNIX` IPC frames (64 MiB cap), `0o700`/`0o600` private `/dev/shm` staging directories/files created without symlink following, and Pillow decompression-bomb / dimension / WAV validation before decoding.
- **SSRF & egress controls:** External trace providers and loggers resolve DNS once, block private/loopback/link-local/metadata/NAT64 addresses, pin the vetted IP with SNI, strip credentials on cross-origin redirects, and enforce byte and wall-clock caps. The Helm `NetworkPolicy` isolates worker egress to DNS, the API, and public HTTPS (blocking `169.254.0.0/16` and IPv6 metadata `fd00:ec2::254/128`).
- **Kubernetes & supply-chain hardening:** All Helm pods run non-root with `allowPrivilegeEscalation: false`, `readOnlyRootFilesystem: true`, `capabilities.drop: ["ALL"]`, `seccompProfile: RuntimeDefault`, `automountServiceAccountToken: false` (except TokenReview on the API), and least-privilege RBAC. Container base images are digest-pinned, Python dependencies are `--require-hashes` locked, release images include SBOM and provenance attestations, and GitHub Actions workflows are commit-SHA pinned.
