#!/usr/bin/env bash
# Exercise the release binaries on a fresh machine, without a database service.
set -euo pipefail
grad_bin=$(command -v "${GRAD_BIN:-grad}")
[[ $grad_bin = /* ]] || grad_bin="$PWD/$grad_bin"
work=$(mktemp -d /tmp/grad-native.XXXXXX)
cd "$work"
work=$PWD
export HOME="$work/home" XDG_CONFIG_HOME="$work/config" XDG_DATA_HOME="$work/data"
mkdir -p "$HOME"
native="$XDG_DATA_HOME/gradiated/local/workspace"
grad_cli() {
  env -i PATH="$PATH" HOME="$HOME" XDG_CONFIG_HOME="$XDG_CONFIG_HOME" XDG_DATA_HOME="$XDG_DATA_HOME" \
    ${LLVM_PROFILE_FILE:+"LLVM_PROFILE_FILE=$LLVM_PROFILE_FILE"} \
    ${GRAD_SMOKE_PYTHON:+"GRAD_TRAINER_PYTHON=$GRAD_SMOKE_PYTHON"} \
    GRAD_TRAINER_DEVICE=cpu OMP_NUM_THREADS=2 DO_NOT_TRACK=1 "$grad_bin" "$@"
}
cleanup() {
  if grad_cli ui --stop >/dev/null; then
    rm -rf "$work"
  else
    echo "Preserved scratch directory at $work after shutdown failure" >&2
    exit 1
  fi
}
trap cleanup EXIT

if [[ $(uname -s) == Darwin && $(uname -m) == arm64 ]]; then
  echo "Plan on Apple silicon without installing the trainer"
  for i in {1..12}; do
    echo '{"messages":[{"role":"user","content":"Say hello '"$i"'"},{"role":"assistant","content":"Hello"}]}'
  done > preview.jsonl
  env -i PATH="$PATH" HOME="$HOME" XDG_DATA_HOME="$XDG_DATA_HOME" DO_NOT_TRACK=1 "$grad_bin" --json train --local --plan --dataset ./preview.jsonl --model test/tiny-qwen3 --recipe sft --name preview > plan.json
  python3 - <<'PY'
import json
from pathlib import Path
plan = json.loads(Path("plan.json").read_text())["data"]
device = plan["device"]
assert device["id"] == "cpu" or (device["id"] == "mps" and device["memory_gib"] > 0)
assert not any(Path.home().rglob("site-packages/torch")), "Preview installed PyTorch"
PY
fi

echo "Concurrent first use starts one authenticated workspace"
grad_cli --json runs list > runs.json &
first=$!
grad_cli --json ui --no-open > link.json
wait "$first"
grad_cli --json whoami > identity.json
cp "$native/server.json" status.json
python3 - <<'PY'
import json, os, sqlite3, urllib.error, urllib.request
from pathlib import Path
state = json.loads(Path("status.json").read_text())
url = f"http://127.0.0.1:{state['port']}"
assert json.loads(Path("link.json").read_text())["data"]["url"] == url + "/runs"
assert json.loads(Path("runs.json").read_text())["data"]["data"] == []
assert Path(state["socket"]).is_socket()
root = Path(os.environ["XDG_DATA_HOME"]) / "gradiated/local"
assert not any((root / name).exists() for name in ("native","postgres"))
db = sqlite3.connect(f"file:{root}/workspace/workspace.sqlite3?mode=ro", uri=True)
assert db.execute("pragma integrity_check").fetchone() == ("ok",)
path = Path(os.environ["XDG_CONFIG_HOME"]) / "gradiated/config.json"
assert path.stat().st_mode & 0o077 == 0
profile = json.loads(path.read_text())["profiles"]["local"]
assert profile["base_url"] == url and profile["workspace"] == "sqlite"
assert json.loads(Path("identity.json").read_text())["data"]["workspace_id"] == "local"
try:
    urllib.request.urlopen(url + "/v1/whoami", timeout=5)
except urllib.error.HTTPError as error:
    assert error.code == 401
else:
    raise AssertionError("The API accepted an unauthenticated request")
PY
echo "Push a dataset and read it back through the API"
printf '%s\n' '{"messages":[{"role":"user","content":"Say hello"},{"role":"assistant","content":"Hello"}]}' > example.jsonl
grad_cli datasets create native-smoke
grad_cli datasets push native-smoke ./example.jsonl
grad_cli --json datasets records native-smoke > before.json
python3 -c 'import json; records = json.load(open("before.json"))["data"]; assert records["total"] == len(records["data"]) == 1'

grad_cli datasets import file ./example.jsonl --dataset native-import --timeout 30
grad_cli --json datasets records native-import > imported.json
python3 -c 'import json; records = json.load(open("imported.json"))["data"]; assert records["total"] == len(records["data"]) == 1'
grad_cli ui --stop
echo "Reading the dataset after shutdown must restart the API automatically"
grad_cli --json datasets records native-smoke > after.json
cmp before.json after.json
cp "$native/server.json" status.json
echo "Recover SQLite after an abrupt exit"
python3 - <<'PYTHON'
import json, os, signal, time
from pathlib import Path
pid = json.loads(Path("status.json").read_text())["pid"]
assert pid > 1
os.kill(pid, signal.SIGKILL)
for _ in range(100):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        break
    time.sleep(0.05)
PYTHON
grad_cli --json datasets records native-smoke > recovered.json
cmp before.json recovered.json
test ! -d "$XDG_DATA_HOME/gradiated/local/postgres"
test ! -d "$native/valkey"
echo "Cancel the active trainer and verify the next job gets its pinned dataset"
grad_cli ui --stop
for i in {1..12}; do
  echo '{"prompt":"Hello '"$i"'","completion":"Hi!"}'
done > tiny.jsonl
# Hold the device until cancelled. Record only the snapshot size.
cat > hold-trainer <<'PY'
#!/usr/bin/env python3
import json, sys, time
from pathlib import Path
job = json.load(sys.stdin)
rows = json.loads(Path(job["records_path"]).read_text())
(Path.home() / job["config"]["name"]).write_text(str(len(rows)))
time.sleep(60)
PY
chmod +x hold-trainer
GRAD_SMOKE_PYTHON="$work/hold-trainer" grad_cli projects create smoke
grad_cli datasets push tiny ./tiny.jsonl
wait_for_snapshot() {
  for _ in {1..200}; do
    if [[ -s "$HOME/$1" ]]; then
      test "$(cat "$HOME/$1")" = 12
      return
    fi
    sleep 0.1
  done
  echo "Timed out waiting for $1 to start" >&2
  return 1
}
grad_cli train --dataset tiny --model test/tiny-qwen3 --recipe sft --name first
wait_for_snapshot first
grad_cli train --dataset tiny --model test/tiny-qwen3 --recipe sft --name second
grad_cli --json runs inspect second > queued.json
python3 -c 'import json; assert json.load(open("queued.json"))["data"]["status"] == "queued"'
grad_cli datasets push tiny ./example.jsonl
grad_cli runs cancel first
wait_for_snapshot second
grad_cli runs cancel second
grad_cli ui --stop
grad_cli --json runs inspect first > cancelled.json
python3 -c 'import json; assert json.load(open("cancelled.json"))["data"]["status"] == "cancelled"'
if [[ ${GRAD_SMOKE_TRAIN:-0} == 1 ]]; then
  echo "Run the actual CPU trainer, follow events, restart and verify the resulting bundle"
  grad_cli datasets push real ./tiny.jsonl
  grad_cli train --dataset real --model test/tiny-qwen3 --recipe sft --project smoke --name smoke --wait --timeout 600
  grad_cli ui --stop
  grad_cli --json runs inspect smoke > run.json
  grad_cli --json runs metrics smoke > metrics.json
  grad_cli artifacts download smoke@latest --output ./adapter
  python3 - <<'PY'
import json
from pathlib import Path
run = json.loads(Path("run.json").read_text())["data"]
assert run["status"] == "completed" and run["artifact_id"].startswith("smoke@")
assert run["project_id"] and run["dataset_version"] == 1
assert run["current_step"] == run["total_steps"] > 0
assert json.loads(Path("metrics.json").read_text())["data"]["data"][-1]["step"] == run["total_steps"]
assert (Path("adapter") / "manifest.json").is_file()
PY
fi
echo "Training catalog restarts the workspace and direct inference stays independent"
grad_cli ui --stop
cp "$native/server.json" stopped.json
grad_cli --profile local --json models list --local > inference.json
cmp "$native/server.json" stopped.json
grad_cli --profile local --json models list > models.json
grad_cli --profile local --json models get Qwen/Qwen3.5-0.8B > model.json
python3 - <<'PYMODELS'
import json
model = json.load(open("model.json"))["data"]
assert model["id"] == "qwen/qwen3.5-0.8b"
assert model in json.load(open("models.json"))["data"]
assert json.load(open("inference.json"))["data"][0]["target"] == "local"
PYMODELS
echo "Upgrade keeps the previous profile and data separate"
grad_cli ui --stop
export XDG_CONFIG_HOME="$work/old-config" XDG_DATA_HOME="$work/old-data"
mkdir -p "$XDG_DATA_HOME/gradiated/local/native" "$XDG_CONFIG_HOME/gradiated"
echo previous > "$XDG_DATA_HOME/gradiated/local/native/sentinel"
python3 - <<'PY'
import json, os, secrets
from pathlib import Path
path = Path(os.environ["XDG_CONFIG_HOME"]) / "gradiated/config.json"
previous = {"base_url": "http://127.0.0.1:18787", "api_key": "grad_local_" + secrets.token_hex(24),
            "secrets_key": secrets.token_hex(32)}
path.write_text(json.dumps({"profiles": {"local": previous, "local-postgres": {"base_url": "https://example.org"}}}))
path.chmod(0o600)
PY
grad_cli --profile local --json runs list > upgraded.json
python3 - <<'PY'
import json, os
from pathlib import Path
path = Path(os.environ["XDG_CONFIG_HOME"]) / "gradiated/config.json"
profiles = json.loads(path.read_text())["profiles"]
assert profiles["local-postgres"]["base_url"] == "https://example.org"
assert profiles["local-postgres-2"]["secrets_key"]
assert profiles["local-postgres-2"]["api_key"] != profiles["local"]["api_key"]
assert profiles["local"]["workspace"] == "sqlite"
assert json.loads(Path("upgraded.json").read_text())["data"]["data"] == []
PY
test "$(cat "$XDG_DATA_HOME/gradiated/local/native/sentinel")" = previous
echo "SQLite workspace smoke test passed"
