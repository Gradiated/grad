#!/usr/bin/env bash
# Build the deployment images and exercise the CLI, SDK and optional UI against
# a disposable Compose project with tiny CPU models and a real S3 endpoint.
# GRAD_BIN=target/debug/grad GRAD_SMOKE_PYTHON=python3 tests/compose/smoke.sh
# GRAD_SMOKE_UI=1 runs the web tests. KEEP=1 retains the project for inspection.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
GRAD=${GRAD_BIN:-grad}
PY=${GRAD_SMOKE_PYTHON:-python3}
if [[ $GRAD == */* && $GRAD != /* ]]; then GRAD="$PWD/$GRAD"; fi
if [[ $PY == */* && $PY != /* ]]; then PY="$PWD/$PY"; fi
export COMPOSE_PROJECT_NAME=${GRAD_SMOKE_PROJECT:-grad-smoke}
unset COMPOSE_PROFILES GRADIATED_API_KEY GRADIATED_BASE_URL
unset GRAD_INFERENCE_BASE_URL GRAD_JUDGE_BASE_URL GRAD_JUDGE_MODELS_JSON
unset GRAD_INFERENCE_API_KEY GRAD_JUDGE_API_KEY
# About 3 GB for the whole stack.
export GRAD_POSTGRES_MEMORY=${GRAD_POSTGRES_MEMORY:-256m}
export GRAD_SERVER_MEMORY=${GRAD_SERVER_MEMORY:-768m}
export GRAD_TRAINER_MEMORY=${GRAD_TRAINER_MEMORY:-2g}
export GRAD_DEV_INFERENCE_MEMORY=${GRAD_DEV_INFERENCE_MEMORY:-768m}

WORK=$(mktemp -d "${TMPDIR:-/tmp}/grad-smoke.XXXXXX")
export XDG_CONFIG_HOME="$WORK/config" XDG_DATA_HOME="$WORK/data" GRADIATED_PROFILE=local
cd "$WORK"
trap 'rm -rf "$WORK"' EXIT

step() { printf '\n== %s (at %ss)\n' "$*" "$SECONDS"; }
fail() { echo "FAIL: $*" >&2; exit 1; }
compose() {
  docker compose -p "$COMPOSE_PROJECT_NAME" --env-file /dev/null \
    -f "$ROOT/server/docker-compose.yml" -f "$ROOT/server/docker-compose.dev-models.yml" \
    -f "$ROOT/tests/compose/smoke.yml" --profile dev-models "$@"
}
check_empty() {
  local label="label=com.docker.compose.project=$COMPOSE_PROJECT_NAME" containers volumes
  containers=$(docker ps -aq --filter "$label")
  volumes=$(docker volume ls -q --filter "$label")
  [[ -z "$containers$volumes" ]] || fail "$COMPOSE_PROJECT_NAME has existing containers or volumes"
}
cleanup() {
  status=$?
  if [ "$status" -ne 0 ]; then
    compose logs --tail 200 >&2 || true
  fi
  if [ "${KEEP:-0}" != 1 ]; then
    compose down --volumes || status=1
    rm -rf "$WORK"
  fi
  exit "$status"
}

# Generate credentials only for this project. Reserve distinct API and S3 ports
# together, since the advertised presigned URL needs its host port before boot.
check_empty
umask 077
"$PY" - "${GRAD_SMOKE_PORT:-0}" > smoke.env <<'PYTHON'
import base64, hashlib, json, os, secrets, socket, sys
from pathlib import Path

with socket.socket() as api, socket.socket() as s3:
    api.bind(("127.0.0.1", int(sys.argv[1])))
    s3.bind(("127.0.0.1", 0))
    port = api.getsockname()[1]
    print(f"GRAD_PORT={port}")
    print(f"GRAD_S3_PORT={s3.getsockname()[1]}")
key = "grad_local_" + secrets.token_hex(24)
print("GRAD_AUTH_MODE=api_key")
print("GRAD_ADMIN_API_KEY_HASH=" + hashlib.sha256(key.encode()).hexdigest())
print("GRAD_DEV_INFERENCE_API_KEY=" + key)
print("GRAD_TRAINER_API_KEY=grad_trainer_" + secrets.token_hex(24))
print("GRAD_SECRETS_KEY=" + base64.b64encode(secrets.token_bytes(32)).decode())
print("GRAD_POSTGRES_PASSWORD=" + secrets.token_hex(20))
print("GRAD_S3_ACCESS_KEY=grad" + secrets.token_hex(8))
print("GRAD_S3_SECRET_KEY=" + secrets.token_hex(24))
profile = {"api_key": key, "base_url": f"http://127.0.0.1:{port}"}
config = Path(os.environ["XDG_CONFIG_HOME"]) / "gradiated/config.json"
config.parent.mkdir(parents=True)
config.write_text(json.dumps({"profiles": {"local": profile}}))
PYTHON
set -a
# shellcheck disable=SC1091
source ./smoke.env
set +a
API_URL="http://127.0.0.1:${GRAD_PORT:?}"
trap cleanup EXIT

step "Build and start the deployment images"
compose up -d --wait --wait-timeout 600 --build
"$GRAD" models list | grep -q test/tiny-qwen3 || fail "tiny model not in the catalog"
step "Reconcile a running project"
compose up -d --wait --wait-timeout 600
[ "$(compose port grad-server 8787)" = "127.0.0.1:$GRAD_PORT" ] || fail "API port changed"

step "CLI quickstart: import, plan, train, download, eval"
for i in $(seq 0 23); do
  printf '{"session_id":"s%s","messages":[{"role":"user","content":"Reset my password %s"},{"role":"assistant","content":"Open Settings, then Security."}]}\n' "$i" "$i"
done > support_traces.jsonl
"$GRAD" datasets import file ./support_traces.jsonl --dataset support-prod | tee import.out
grep -q "24 imported" import.out || fail "import"
TRAIN=(--dataset support-prod --name support-sft --recipe sft --model test/tiny-qwen3 --batch-size 8)
"$GRAD" train "${TRAIN[@]}" --plan
"$GRAD" train "${TRAIN[@]}" --max-cost-usd 5 --wait | tee train.out
grep -Eq "artifact[[:space:]]+support-sft@" train.out || fail "train"
"$GRAD" artifacts download support-sft@latest --output ./support-sft
[[ -f support-sft/adapter_config.json && -f support-sft/adapter_model.safetensors ]] || fail "artifact files"
printf -- '- name: nonempty\n  kind: validator\n  validator: non_empty\n- name: overlap\n  kind: judge\n  model: test/tiny-judge\n' > rubric.yaml
"$GRAD" eval --name smoke --models support-sft@latest,test/tiny-qwen3 --dataset support-prod \
  --rubric rubric.yaml --limit 5 --baseline test/tiny-qwen3 --wait | tee eval.out
grep -q "support-sft@" eval.out || fail "eval model"
grep -q "completed" eval.out || fail "eval status"
EVAL_ID=$("$GRAD" --json evals list | "$PY" -c 'import json,sys; print(next(e["id"] for e in json.load(sys.stdin)["data"]["data"] if e["name"] == "smoke"))')
"$GRAD" --json evals get "$EVAL_ID" > eval.json
# Real outputs from grad-dev-inference: every task generated and judged, no errors.
"$PY" - eval.json <<'PY' || fail "eval report"
import json, sys
ev = json.load(open(sys.argv[1]))["data"]
assert ev["status"] == "completed", ev["status"]
assert ev["judge_models"] == ["test/tiny-judge"], ev["judge_models"]
rows = {r["model"]: r for r in ev["summary"]}
assert set(rows) == {"test/tiny-qwen3"} | {m for m in rows if m.startswith("support-sft@")} and len(rows) == 2, rows
for row in rows.values():
    assert row["tasks"] == 5 and row["errors"] == 0 and row["tokens_per_task"] > 0, row
print("eval report ok:", {m: r["overall"] for m, r in rows.items()})
PY
"$GRAD" evals results "$EVAL_ID" | tee eval-results.out
grep -q "support-sft@" eval-results.out || fail "eval results"

step "README quickstart: a router on examples/support_traces.jsonl (dev models)"
"$GRAD" datasets import file "$ROOT/examples/support_traces.jsonl" --dataset support-traces | tee readme-import.out
grep -q "96 imported" readme-import.out || fail "README import"
"$GRAD" train --dataset support-traces --name support-router --recipe router --model test/tiny-qwen3 \
  --set rubric=resolved --max-cost-usd 1 --wait | tee router.out
grep -Eq "artifact[[:space:]]+support-router@" router.out || fail "README router"
"$GRAD" artifacts download support-router@latest --output ./support-router
test -f support-router/router_config.json || fail "router artifact files"

step "integrations (credentials sealed with GRAD_SECRETS_KEY from this test)"
printf 'hf_smoke_not_a_real_token' | "$GRAD" integrations add huggingface --name hf-token --credentials-stdin | tee integrations.out
"$GRAD" integrations list | tee -a integrations.out
grep -q hf-token integrations.out || fail "integration not listed"
grep -q hf_smoke_not_a_real_token integrations.out && fail "credential echoed"

step "Python SDK quickstart"
PYTHONPATH="$ROOT/sdks/python" "$PY" "$ROOT/tests/compose/smoke_sdk.py"

if [ "${GRAD_SMOKE_UI:-0}" = 1 ]; then
  step "web console: runs and the judged eval's report (server/ui live tests)"
  GRAD_LIVE_BASE_URL=$API_URL GRAD_LIVE_API_KEY=${GRAD_DEV_INFERENCE_API_KEY:?} GRAD_LIVE_EVAL_ID=$EVAL_ID \
    pnpm -C "$ROOT/server/ui" exec vitest run --config vitest.live.config.ts || fail "web console"
fi

step "Deployment health and logs"
compose exec -T grad-server grad-server health ready
compose logs --tail 20 grad-server | grep -q "grad-server listening" || fail "logs"
compose exec -T valkey valkey-cli SET smoke:restart persisted | grep -qx OK || fail "Valkey write"

step "Restart the stack and verify persistence"
compose down
compose up -d --wait --wait-timeout 600
compose exec -T valkey valkey-cli GET smoke:restart | grep -qx persisted || fail "Valkey data lost"
"$GRAD" --json runs list > runs.out
grep -q '"support-sft"' runs.out || fail "run lost across restart"
"$GRAD" integrations list | grep -q hf-token || fail "integration lost across restart"
rm -rf support-sft
"$GRAD" artifacts download support-sft@latest --output ./support-sft
test -f support-sft/adapter_model.safetensors || fail "artifact lost across restart"

if [ "${KEEP:-0}" = 1 ]; then
  echo "Retained $COMPOSE_PROJECT_NAME with its isolated configuration in $WORK"
else
  step "Remove the project and volumes"
  compose down --volumes
  check_empty
  trap - EXIT
  rm -rf "$WORK"
fi
echo "compose smoke test passed"
