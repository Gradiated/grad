#!/usr/bin/env bash
# Dataset scale run on a dev VM: boots grad at a commit and runs harness.py at each size.
#
#   vm-run.sh COMMIT [ROWS ...]          # e.g. vm-run.sh origin/main 100000000 1000000000
#
# Run it on the VM (Ubuntu 24.04, sudo, a large data disk). It installs Docker, Node 22, pnpm
# and uv if missing, clones github.com/Gradiated/grad at COMMIT (a SHA, a branch, or pull/N),
# installs server/api and the trainer's CPU lock, and runs the harness once per ROWS value,
# each on a fresh stack (Postgres and grad-server here, import workers here).
#
# Storage, chosen by environment:
#   S3_MODE=local (default)  SeaweedFS in Docker on DATA_DIR: no egress costs, any size.
#   S3_MODE=aws              DEV_TRAINING_S3_BUCKET (S3_REGION, default us-east-1) with the
#                            VM's default AWS credentials, which must allow read and write under
#                            ws/<workspace>/, staging/<workspace>/ and RESULTS_PREFIX/ (scope
#                            them to those prefixes: grad-server's orphan sweep lists ws/).
#                            Every size gets its own workspace, ws_dsscale_<run>_<rows>, and its
#                            objects are deleted after the size finishes.
# Reading S3 from outside AWS costs egress (about $0.09/GB): a size's import, folds, filters
# and training read each read the dataset (about 430 B/row at the small profile), so prefer
# S3_MODE=local past 10M rows and keep aws runs small.
#
# Other knobs: DATA_DIR (default /data/dsscale), WORKERS (import workers, default nproc/4),
# PROFILE (small), SYNCS (10), RUN_ID (a timestamp), HARNESS_ARGS (extra harness flags),
# RESULTS_PREFIX (s3 key prefix for results.tgz; empty: keep them only on the VM).
# Results: $DATA_DIR/results/<run>/<rows>/{results.json,results.md,logs/} and
# $DATA_DIR/results-<run>.tgz.
set -euo pipefail

COMMIT="${1:?usage: vm-run.sh COMMIT [ROWS ...]}"
shift
SIZES=("${@:-100000000}")
DATA_DIR="${DATA_DIR:-/data/dsscale}"
S3_MODE="${S3_MODE:-local}"
S3_REGION="${S3_REGION:-us-east-1}"
WORKERS="${WORKERS:-$(( $(nproc) / 4 ))}"
PROFILE="${PROFILE:-small}"
SYNCS="${SYNCS:-10}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%d%H%M)}"
SRC="$DATA_DIR/grad"
OUT="$DATA_DIR/results/$RUN_ID"
export TMPDIR="$DATA_DIR/tmp"
export PATH="$HOME/.local/bin:/usr/local/node/bin:$PATH"

log() { echo "[$(date -u +%H:%M:%S)] $*"; }
# A fold opens every input Parquet file; a login shell's 1024 is far below a pod's default.
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true

sudo mkdir -p "$DATA_DIR" && sudo chown "$(id -u):$(id -g)" "$DATA_DIR"
mkdir -p "$TMPDIR" "$OUT"

# --- Tools -----------------------------------------------------------------------------------
if ! command -v docker >/dev/null; then
  log "installing docker"
  sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq docker.io git zstd >/dev/null
fi
# A throwaway dev VM: let this user reach the daemon without a new login.
sudo chmod 666 /var/run/docker.sock
if ! command -v node >/dev/null || [[ "$(node --version)" != v22* ]]; then
  log "installing node 22"
  curl -fsSL https://nodejs.org/dist/v22.23.4/node-v22.23.4-linux-x64.tar.xz -o "$TMPDIR/node.tar.xz"
  sudo mkdir -p /usr/local/node && sudo tar -xJf "$TMPDIR/node.tar.xz" -C /usr/local/node --strip-components=1
fi
# The pnpm mise.toml pins (a newer one refuses esbuild's build script).
PNPM=(env COREPACK_ENABLE_DOWNLOAD_PROMPT=0 corepack pnpm@10.34.5)
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
command -v aws >/dev/null || uv tool install -q awscli

# --- grad at COMMIT --------------------------------------------------------------------------
if [ ! -d "$SRC/.git" ]; then git clone -q https://github.com/Gradiated/grad "$SRC"; fi
git -C "$SRC" fetch -q origin '+refs/heads/*:refs/remotes/origin/*'
case "$COMMIT" in
  pull/*) git -C "$SRC" fetch -q origin "$COMMIT/head" && git -C "$SRC" checkout -q --detach FETCH_HEAD ;;
  *) git -C "$SRC" checkout -q --detach "$COMMIT" ;;
esac
SHA=$(git -C "$SRC" rev-parse --short HEAD)
log "grad $SHA"
(cd "$SRC/server/api" && "${PNPM[@]}" install --frozen-lockfile --silent)
if [ ! -x "$DATA_DIR/venv/bin/python" ]; then uv venv -q -p 3.13 "$DATA_DIR/venv"; fi
uv pip install -q -p "$DATA_DIR/venv/bin/python" -r "$SRC/server/trainer/requirements-cpu.lock"
PY="$DATA_DIR/venv/bin/python"
export GRAD_REPO="$SRC"
# The harness of this checkout's revision may be older than the one running this script.
HARNESS_DIR="$(cd "$(dirname "$0")" && pwd)"

# --- Runs ------------------------------------------------------------------------------------
for ROWS in "${SIZES[@]}"; do
  WS="ws_dsscale_${RUN_ID}_${ROWS}"
  DIR="$OUT/$ROWS"
  mkdir -p "$DIR"
  args=(--rows "$ROWS" --profile "$PROFILE" --workers "$WORKERS" --workspace "$WS" --out "$DIR"
        --tmp "$TMPDIR/harness-$ROWS" --data-dir "$DATA_DIR/stack" --python "$PY" --syncs "$SYNCS"
        --gen-procs "$(nproc)" --shard-rows "$(( ROWS >= 100000000 ? 6000000 : 1000000 ))"
        --batch-shards "$(( WORKERS > 2 ? WORKERS : 2 ))" --parallel-imports "$(( WORKERS > 2 ? WORKERS : 2 ))")
  if [ "$S3_MODE" = aws ]; then
    args+=(--s3-bucket "${DEV_TRAINING_S3_BUCKET:?set DEV_TRAINING_S3_BUCKET}" --s3-region "$S3_REGION")
  fi
  log "harness: $ROWS rows, $WORKERS workers, S3 $S3_MODE"
  # shellcheck disable=SC2086
  (cd "$SRC" && GRAD_TRAINER_PYTHON="$PY" "$PY" "$HARNESS_DIR/harness.py" "${args[@]}" ${HARNESS_ARGS:-}) \
    > "$DIR/harness.log" 2>&1 || log "harness exited non-zero for $ROWS (see $DIR/harness.log)"
  # A container restart resets its cgroup's OOM counter: keep the kernel's record of the kills.
  sudo dmesg -T 2>/dev/null | grep -iE "oom-kill|out of memory" > "$DIR/kernel-oom.log" || true
  if [ "$S3_MODE" = aws ]; then
    log "deleting s3://$DEV_TRAINING_S3_BUCKET/{ws,staging}/$WS/"
    aws s3 rm --recursive --only-show-errors "s3://$DEV_TRAINING_S3_BUCKET/ws/$WS/" || true
    aws s3 rm --recursive --only-show-errors "s3://$DEV_TRAINING_S3_BUCKET/staging/$WS/" || true
  fi
  rm -rf "$DATA_DIR/stack" "$TMPDIR/harness-$ROWS"
  tail -n 40 "$DIR/results.md" || true
done

tar -czf "$DATA_DIR/results-$RUN_ID.tgz" -C "$DATA_DIR/results" "$RUN_ID"
if [ -n "${RESULTS_PREFIX:-}" ]; then
  aws s3 cp --only-show-errors "$DATA_DIR/results-$RUN_ID.tgz" "s3://${DEV_TRAINING_S3_BUCKET:?}/$RESULTS_PREFIX/results-$RUN_ID.tgz"
fi
log "done: $DATA_DIR/results-$RUN_ID.tgz"
