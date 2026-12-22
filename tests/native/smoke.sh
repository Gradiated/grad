#!/usr/bin/env bash
# Exercise the release binaries with an empty home as an unprivileged user.
# GRAD_BIN=target/debug/grad GRAD_VALKEY_BIN=/path/to/grad-valkey-server tests/native/smoke.sh
# With a release archive the sibling grad-valkey-server is discovered automatically.
# GRAD_SMOKE_IMPORT=1 also provisions the full trainer and exercises a queued import.
set -euo pipefail

if [[ $EUID -eq 0 ]]; then
  echo "Run the native smoke test as a regular user. Managed PostgreSQL refuses root." >&2
  exit 1
fi

grad_bin=$(command -v "${GRAD_BIN:-grad}")
[[ $grad_bin = /* ]] || grad_bin="$PWD/$grad_bin"
valkey_bin=${GRAD_VALKEY_BIN:-}
[[ -z $valkey_bin || $valkey_bin = /* ]] || valkey_bin="$PWD/$valkey_bin"
# macOS runner TMPDIRs are long. Keep this scratch home and all socket
# paths below Darwin's 104-byte sockaddr_un.sun_path limit.
work=$(mktemp -d /tmp/grad-native.XXXXXX)
cd "$work"
work=$PWD
export HOME="$work/home" XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data"
mkdir -p "$HOME"
native="$XDG_DATA_HOME/gradiated/local/native"

# Isolate even when the developer has a default cloud profile, database URL,
# S3 credentials, or Redis instance in their shell.
grad_cli() {
  env -i PATH="$PATH" HOME="$HOME" XDG_CONFIG_HOME="$XDG_CONFIG_HOME" XDG_DATA_HOME="$XDG_DATA_HOME" \
    DO_NOT_TRACK=1 ${valkey_bin:+"GRAD_VALKEY_BIN=$valkey_bin"} "$grad_bin" "$@"
}
cleanup() {
  if grad_cli local down >/dev/null; then
    rm -rf "$work"
  else
    echo "Could not stop the native server. Preserved scratch directory at $work." >&2
    exit 1
  fi
}
trap cleanup EXIT

port=$(python3 - <<'PY'
import socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])
PY
)

check_ready() {
  grad_cli --json local status > status.json
  grad_cli --json whoami > identity.json
  python3 - "$port" <<'PY'
import json, os, sys, urllib.error, urllib.request
from pathlib import Path
url = f"http://127.0.0.1:{sys.argv[1]}"
state = json.loads(Path("status.json").read_text())["data"]
assert state["running"] and state["healthy"] and state["base_url"] == url
assert state["device"] == "cpu" and state["profile"] == "local"
root = Path(os.environ["XDG_DATA_HOME"]) / "gradiated/local/native"
control = json.loads((root / "server.json").read_text())
assert control["pid"] == state["pid"] and control["device"] == "cpu"
assert Path(control["socket"]).is_socket() and len(os.fsencode(control["socket"])) < 104
path = Path(os.environ["XDG_CONFIG_HOME"]) / "gradiated/config.json"
assert path.stat().st_mode & 0o077 == 0
config = json.loads(path.read_text())
assert config["default_profile"] == "local" and config["profiles"]["local"]["base_url"] == url
assert json.loads(Path("identity.json").read_text())["data"]["workspace_id"] == "local"
try:
    urllib.request.urlopen(url + "/v1/whoami", timeout=5)
except urllib.error.HTTPError as error:
    assert error.code == 401
else:
    raise AssertionError("The API accepted an unauthenticated request")
PY
}

stop_server() {
  grad_cli local down
  grad_cli --json local status > status.json
  python3 -c 'import json; s = json.load(open("status.json"))["data"]; assert not s["running"] and not s["healthy"]'
  test ! -f "$native/database/pgdata-17/postmaster.pid"
  test ! -S "$native/valkey/valkey.sock"
}

if [[ $(uname -s) == Darwin && $(uname -m) == arm64 ]]; then
  echo "Plan on Apple silicon without installing the trainer"
  for i in {1..12}; do
    echo '{"messages":[{"role":"user","content":"Say hello '"$i"'"},{"role":"assistant","content":"Hello"}]}'
  done > preview.jsonl
  grad_cli --json train --local --plan --dataset ./preview.jsonl --model test/tiny-qwen3 --recipe sft --name preview > plan.json
  python3 - <<'PY'
import json
from pathlib import Path
plan = json.loads(Path("plan.json").read_text())["data"]
device = plan["device"]
assert device["id"] == "cpu" or (device["id"] == "mps" and device["memory_gib"] > 0)
assert not any(Path.home().rglob("site-packages/torch")), "Preview installed PyTorch"
PY
fi

echo "Start with managed PostgreSQL and Valkey, then verify the saved profile"
grad_cli local up -d --device cpu --port "$port" --timeout 180 2> startup.log || { cat startup.log >&2; exit 1; }
grep -q 'Downloading PostgreSQL 17' startup.log
check_ready
test -f "$native/database/pgdata-17/postmaster.pid"
test -S "$native/valkey/valkey.sock"
grad_cli local logs --tail 200 > server.log
grep -q 'grad-server listening' server.log
grad_cli --json local up -d --device cpu > repeated.json
python3 -c 'import json; assert json.load(open("repeated.json"))["data"]["pid"] == json.load(open("status.json"))["data"]["pid"]'

echo "Push a dataset and read it back through the API"
printf '%s\n' '{"messages":[{"role":"user","content":"Say hello"},{"role":"assistant","content":"Hello"}]}' > example.jsonl
grad_cli datasets create native-smoke
grad_cli datasets push native-smoke ./example.jsonl
grad_cli --json datasets records native-smoke > before.json
python3 -c 'import json; records = json.load(open("before.json"))["data"]; assert records["total"] == len(records["data"]) == 1'

# Queued imports also install the training dependencies. Keep the standard
# package smoke runnable on hosts with only the CPU preview interpreter.
if [[ ${GRAD_SMOKE_IMPORT:-0} == 1 ]]; then
  echo "Import a dataset with the managed Python worker"
  grad_cli datasets import file ./example.jsonl --dataset native-import --timeout 600
  grad_cli --json datasets records native-import > imported.json
  python3 -c 'import json; records = json.load(open("imported.json"))["data"]; assert records["total"] == len(records["data"]) == 1'
fi
stop_server

echo "Restart on the saved port and verify both metadata and record contents"
grad_cli local up -d --device cpu --timeout 180
check_ready
grad_cli --json datasets records native-smoke > after.json
python3 -c 'import json; assert json.load(open("before.json"))["data"] == json.load(open("after.json"))["data"]'
echo "Recover the managed services after an abrupt server exit"
# status.json comes from check_ready against our private temporary profile.
python3 - <<'PYTHON'
import json, os, signal, time
from pathlib import Path
pid = json.loads(Path("status.json").read_text())["data"]["pid"]
assert pid > 1
os.kill(pid, signal.SIGKILL)
for _ in range(100):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        break
    time.sleep(0.05)
PYTHON
grad_cli local up -d --device cpu --timeout 180
check_ready
grad_cli --json datasets records native-smoke > recovered.json
python3 -c 'import json; assert json.load(open("before.json"))["data"] == json.load(open("recovered.json"))["data"]'
stop_server
echo "Reset data without losing the cached PostgreSQL distribution"
grad_cli local reset --yes
test ! -e "$native"
test -x "$XDG_DATA_HOME"/gradiated/local/postgres/pg-17.*/bin/pg_ctl
grad_cli local up -d --device cpu --port "$port" --timeout 60
check_ready
grad_cli local logs --tail 200 > warm.log
if grep -q 'Downloading PostgreSQL' warm.log; then
  echo "Reset lost the PostgreSQL cache" >&2
  exit 1
fi
stop_server
echo "Native lifecycle smoke test passed"
