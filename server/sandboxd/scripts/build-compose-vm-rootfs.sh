#!/usr/bin/env bash
# Build a reproducible AWS Firecracker guest rootfs + vmlinux kernel for
# VM-wrapped Docker Compose stacks (e.g. PostHog-class multi-service environments
# on AWS EC2 .metal KVM hosts).
#
# Usage:
#   ./build-compose-vm-rootfs.sh [--output-dir /var/lib/grad-sandboxd] \
#       [--size-mb 16384] [--arch x86_64|aarch64] [--dry-run]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SANDBOXD_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
GUEST_AGENT_SRC="${SANDBOXD_DIR}/guest_agent/agent.py"

OUTPUT_DIR="${GRAD_FIRECRACKER_ASSETS_DIR:-/var/lib/grad-sandboxd/firecracker}"
SIZE_MB="${GRAD_COMPOSE_ROOTFS_SIZE_MB:-16384}"
ARCH="${GRAD_FIRECRACKER_ARCH:-$(uname -m)}"
BASE_IMAGE="${GRAD_COMPOSE_BASE_IMAGE:-ubuntu:24.04}"
FIRECRACKER_KERNEL_URL="${GRAD_FIRECRACKER_KERNEL_URL:-}"
DRY_RUN="false"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --size-mb)    SIZE_MB="$2"; shift 2 ;;
    --arch)       ARCH="$2"; shift 2 ;;
    --base-image) BASE_IMAGE="$2"; shift 2 ;;
    --kernel-url) FIRECRACKER_KERNEL_URL="$2"; shift 2 ;;
    --dry-run)    DRY_RUN="true"; shift ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

case "${ARCH}" in
  x86_64|amd64)
    FC_ARCH="x86_64"
    DOCKER_PLATFORM="linux/amd64"
    DEFAULT_KERNEL_URL="https://s3.amazonaws.com/spec.ccfc.min/firecracker-ci/v1.10/x86_64/vmlinux-5.10.225"
    ;;
  aarch64|arm64)
    FC_ARCH="aarch64"
    DOCKER_PLATFORM="linux/arm64"
    DEFAULT_KERNEL_URL="https://s3.amazonaws.com/spec.ccfc.min/firecracker-ci/v1.10/aarch64/vmlinux-5.10.225"
    ;;
  *)
    echo "Unsupported architecture: ${ARCH} (expected x86_64 or aarch64)" >&2
    exit 2
    ;;
esac

KERNEL_URL="${FIRECRACKER_KERNEL_URL:-${DEFAULT_KERNEL_URL}}"
ROOTFS_OUT="${OUTPUT_DIR}/compose-rootfs-${FC_ARCH}.ext4"
KERNEL_OUT="${OUTPUT_DIR}/vmlinux-${FC_ARCH}"

if [[ ! -f "${GUEST_AGENT_SRC}" ]]; then
  echo "Guest agent not found at ${GUEST_AGENT_SRC}" >&2
  exit 1
fi

echo "==> grad-sandboxd Firecracker Compose VM Rootfs Builder"
echo "    arch:        ${FC_ARCH} (${DOCKER_PLATFORM})"
echo "    base image:  ${BASE_IMAGE}"
echo "    rootfs size: ${SIZE_MB} MiB"
echo "    rootfs out:  ${ROOTFS_OUT}"
echo "    kernel out:  ${KERNEL_OUT}"
echo "    kernel url:  ${KERNEL_URL}"

if [[ "${DRY_RUN}" == "true" ]]; then
  echo "[dry-run] Validated inputs; exiting without modifying disk."
  exit 0
fi

for cmd in docker mkfs.ext4 curl tar; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "Required command not found: ${cmd}" >&2
    exit 1
  fi
done

mkdir -p "${OUTPUT_DIR}"
WORK_DIR="$(mktemp -d -t grad-fc-compose-rootfs.XXXXXX)"
trap 'rm -rf "${WORK_DIR}"' EXIT

if [[ ! -f "${KERNEL_OUT}" ]]; then
  echo "==> Downloading Firecracker vmlinux kernel..."
  curl -fsSL -o "${KERNEL_OUT}.tmp" "${KERNEL_URL}"
  mv "${KERNEL_OUT}.tmp" "${KERNEL_OUT}"
fi

cat > "${WORK_DIR}/Dockerfile" <<'DOCKERFILE'
ARG BASE_IMAGE=ubuntu:24.04
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      gnupg \
      iproute2 \
      iptables \
      kmod \
      procps \
      python3 \
      tar \
      gzip \
      uidmap \
    && install -m 0755 -d /etc/apt/keyrings \
    && curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc \
    && chmod a+r /etc/apt/keyrings/docker.asc \
    && . /etc/os-release \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" \
         > /etc/apt/sources.list.d/docker.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
      docker-ce \
      docker-ce-cli \
      containerd.io \
      docker-compose-plugin \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/grad-compose /workspace /var/lib/docker /run /tmp
DOCKERFILE

IMAGE_TAG="grad-sandboxd-compose-rootfs:${FC_ARCH}"
echo "==> Building rootfs container image (${IMAGE_TAG})..."
docker build \
  --platform "${DOCKER_PLATFORM}" \
  --build-arg "BASE_IMAGE=${BASE_IMAGE}" \
  -t "${IMAGE_TAG}" \
  "${WORK_DIR}"

STAGING="${WORK_DIR}/staging"
mkdir -p "${STAGING}"
CID="$(docker create --platform "${DOCKER_PLATFORM}" "${IMAGE_TAG}" /bin/true)"
trap 'docker rm -f "${CID}" >/dev/null 2>&1 || true; rm -rf "${WORK_DIR}"' EXIT

echo "==> Exporting container filesystem..."
docker export "${CID}" | tar -xf - -C "${STAGING}"
docker rm -f "${CID}" >/dev/null

echo "==> Injecting /sbin/grad-guest-agent and /sbin/grad-init..."
install -m 0755 "${GUEST_AGENT_SRC}" "${STAGING}/sbin/grad-guest-agent"

cat > "${STAGING}/sbin/grad-init" <<'INIT_SH'
#!/bin/sh
set -eu
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

mount -t proc proc /proc 2>/dev/null || true
mount -t sysfs sysfs /sys 2>/dev/null || true
mount -t devtmpfs devtmpfs /dev 2>/dev/null || true
mkdir -p /dev/pts /dev/shm /run /tmp /sys/fs/cgroup /opt/grad-compose /workspace
mount -t devpts devpts /dev/pts 2>/dev/null || true
mount -t tmpfs tmpfs /run 2>/dev/null || true
mount -t tmpfs tmpfs /tmp 2>/dev/null || true
mount -t cgroup2 none /sys/fs/cgroup 2>/dev/null || true

ip link set lo up 2>/dev/null || true
ip addr add 127.0.0.1/8 dev lo 2>/dev/null || true
hostname grad-compose-vm 2>/dev/null || true

# Start containerd and dockerd inside the microVM for VM-wrapped Compose stacks.
containerd >/var/log/containerd.log 2>&1 &
dockerd --iptables=false --ip-masq=false --storage-driver=overlay2 >/var/log/dockerd.log 2>&1 &

exec python3 /sbin/grad-guest-agent --vsock-port "${GRAD_GUEST_VSOCK_PORT:-5252}"
INIT_SH
chmod 0755 "${STAGING}/sbin/grad-init"

echo "==> Building ${SIZE_MB} MiB sparse ext4 image at ${ROOTFS_OUT}..."
TMP_IMG="${ROOTFS_OUT}.tmp"
rm -f "${TMP_IMG}"
truncate -s "${SIZE_MB}M" "${TMP_IMG}"
mkfs.ext4 -d "${STAGING}" -F -L grad-compose-rootfs "${TMP_IMG}"
mv "${TMP_IMG}" "${ROOTFS_OUT}"

echo "==> Done!"
echo "Export in grad-sandboxd:"
echo "  export GRAD_FIRECRACKER_KERNEL=${KERNEL_OUT}"
echo "  export GRAD_FIRECRACKER_COMPOSE_ROOTFS=${ROOTFS_OUT}"
