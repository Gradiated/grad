# `grad-sandboxd`

HTTP Sandbox Daemon for Gradiated remote isolated environments.

Supports both self-hosted deployments and Gradiated Cloud through a unified v1 wire contract and three interchangeable isolation drivers:

- **AWS Firecracker (`firecracker`)** — KVM microVMs on AWS `.metal` hosts with zero-NIC `AF_VSOCK` guest agent RPC, Copy-on-Write ext4 rootfs caching, ~150ms VM pause/snapshot/fork restores, optional `jailer` chroot/cgroup isolation, and VM-wrapped Docker Compose stacks (for multi-service environments like PostHog).
- **Kubernetes (`kubernetes`)** — Hardened Pods with optional `RuntimeClass` isolation (`kata-fc`, `kata-qemu`, `gvisor`), multi-container sidecar Pods translated from `compose_yaml`, and default-deny `NetworkPolicy` isolation.
- **Docker (`docker`)** — Single-container sandboxes, `dockerfile_tar_b64` builds, `docker compose` multi-service stacks (with `internal: true` networks under `network="none"`), and `docker commit` snapshots.

## Quick Start

```bash
cd server/sandboxd
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

GRAD_SANDBOX_TOKEN="change-me" grad-sandboxd --host 127.0.0.1 --port 8790
```

## API Overview (`v1`)

When `GRAD_SANDBOX_TOKEN` is set, all `/v1/*` routes require `Authorization: Bearer <token>`. `GET /health` is unauthenticated for Kubernetes and Docker probes.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Daemon health, available drivers, active sandbox count |
| `GET /v1/capabilities` | Available drivers, default driver, snapshot support, capacity |
| `POST /v1/sandboxes` | Provision a sandbox (image, Dockerfile tar, Compose YAML, or snapshot) |
| `GET /v1/sandboxes` | List active sandbox leases |
| `GET /v1/sandboxes/{id}` | Inspect a sandbox lease |
| `POST /v1/sandboxes/{id}/heartbeat` | Extend lease TTL |
| `POST /v1/sandboxes/{id}/exec` | Execute command (argv or shell string) with timeout & env |
| `GET /v1/sandboxes/{id}/files?path=...` | Download raw file bytes |
| `PUT /v1/sandboxes/{id}/files?path=...` | Upload raw file bytes |
| `POST /v1/sandboxes/{id}/archive/upload?dest=...` | Safely extract validated `tar.gz` (blocks path traversal & escaping symlinks) |
| `GET /v1/sandboxes/{id}/archive/download?src=...` | Download directory or file as `tar.gz` |
| `POST /v1/sandboxes/{id}/snapshot` | Snapshot a running sandbox (Firecracker VM snapshot or Docker commit) |
| `POST /v1/sandboxes/{id}/proxy` | Register an SSRF-guarded authenticated proxy route for `network="none"` sandboxes |
| `DELETE /v1/sandboxes/{id}` | Idempotently destroy a sandbox and revoke its proxies |

## Key Environment Variables

- `GRAD_SANDBOX_HOST` (default `0.0.0.0`), `GRAD_SANDBOX_PORT` (default `8790`)
- `GRAD_SANDBOX_TOKEN` — optional bearer secret for `/v1/*`
- `GRAD_SANDBOX_DRIVER` — `auto`, `firecracker`, `kubernetes`, or `docker`
- `GRAD_SANDBOX_MAX_SANDBOXES` (default `64`), `GRAD_SANDBOX_REAP_INTERVAL_S` (default `5.0`)
- `GRAD_SANDBOX_PROXY_ALLOW_PRIVATE` / `GRAD_SANDBOX_PROXY_ALLOW_CIDRS` / `GRAD_SANDBOX_PROXY_ALLOW_HOSTS` — explicit SSRF allowlist for private/loopback proxy targets (cloud metadata `169.254.0.0/16` and `fd00:ec2::254` remain unconditionally blocked)
- `GRAD_FIRECRACKER_BIN`, `GRAD_FIRECRACKER_JAILER_BIN`, `GRAD_FIRECRACKER_KERNEL`, `GRAD_FIRECRACKER_COMPOSE_ROOTFS`, `GRAD_FIRECRACKER_CACHE_DIR`
- `GRAD_K8S_NAMESPACE`, `GRAD_K8S_RUNTIME_CLASS` (e.g. `kata-fc` or `gvisor`)

## Building Firecracker Compose VM Rootfs

```bash
./scripts/build-compose-vm-rootfs.sh --output-dir /var/lib/grad-sandboxd/firecracker --size-mb 16384
```

## Running Tests

```bash
pytest -v
```
