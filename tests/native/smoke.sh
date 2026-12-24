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
    ${GRAD_SMOKE_SERVER:+"GRAD_SERVER_BIN=$GRAD_SMOKE_SERVER"} \
    ${LLVM_PROFILE_FILE:+"LLVM_PROFILE_FILE=$LLVM_PROFILE_FILE"} \
    ${GRAD_SMOKE_PYTHON:+"GRAD_TRAINER_PYTHON=$GRAD_SMOKE_PYTHON"} \
    GRAD_TRAINER_DEVICE=cpu OMP_NUM_THREADS=2 DO_NOT_TRACK=1 "$grad_bin" "$@"
}
cleanup() {
  if grad_cli ui --stop --force >/dev/null; then
    rm -rf "$work"
  else
    echo "Preserved scratch directory at $work after shutdown failure" >&2
    exit 1
  fi
}
trap cleanup EXIT

if grad_cli --json local up 2> legacy-command.json; then
  echo "The old launcher should be unavailable" >&2
  exit 1
fi
grep -q 'grad ui' legacy-command.json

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
cat > layouts.jsonl <<'JSONL'
{"instruction":"Hey","input":"there","output":"Hi!","id":42}
{"conversations":[{"from":"human","value":"hello"},{"from":"gpt","value":"hi"}],"system":"Be brief"}
{"prompt":"Greetings","completion":"Hello"}
{"prompt":"Choose","chosen":"yes","rejected":"no"}
{"question":"2+2","answer":"4"}
{"question":42,"answer":42}
{"problem":"3+3","solution":"6"}
JSONL
grad_cli datasets import file ./layouts.jsonl --dataset layouts --timeout 30
grad_cli --json datasets records layouts > layouts.json
grad_cli --json datasets imports list --dataset native-import --limit 1 > filtered.json
python3 - <<'PY'
import json
rows = json.load(open("layouts.json"))["data"]["data"]
assert len(rows) == 7
assert any(r.get("prompt") == "Greetings" and r["completion"] == "Hello" and "messages" not in r for r in rows)
assert any(r.get("prompt") == "Choose" and r["chosen"] == "yes" and r["rejected"] == "no" for r in rows)
assert any(r.get("prompt") == "42" and r["expected_output"] == 42 for r in rows)
assert any(r.get("prompt") == "Hey\n\nthere" and r["completion"] == "Hi!" and r["id"] == "42" for r in rows)
assert any([m["role"] for m in r.get("messages", [])] == ["system","user","assistant"] for r in rows)
assert {r["expected_output"] for r in rows if "expected_output" in r} == {"4","6",42}
jobs = json.load(open("filtered.json"))["data"]["data"]
assert [job["dataset"] for job in jobs] == ["native-import"]
PY
grad_cli ui --stop
echo "Reading the dataset after shutdown must restart the API automatically"
grad_cli --json datasets records native-smoke > after.json
cmp before.json after.json
echo "Recover SQLite after an abrupt exit"
signal_workspace() {
  python3 - "$native/server.json" "$1" <<'PYTHON'
import json, os, signal, sys, time
from pathlib import Path
pid = json.loads(Path(sys.argv[1]).read_text())["pid"]
assert pid > 1
if sys.argv[2] == "group":
    assert os.getpgid(pid) == pid and pid != os.getpgrp()
    os.killpg(pid, signal.SIGINT)
else:
    os.kill(pid, signal.SIGKILL)
for _ in range(100):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        break
    time.sleep(0.05)
PYTHON
}
signal_workspace crash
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
import fcntl, json, os, sys, time
from pathlib import Path
lock = (Path.home() / "device").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
job = json.load(sys.stdin)
(Path.home() / (job["config"]["name"] + ".pid")).write_text(str(os.getpid()))
rows = json.loads(Path(job["records_path"]).read_text())
(Path.home() / job["config"]["name"]).write_text(str(len(rows)))
if job["config"]["name"] == "first":
    print(json.dumps({"step": 1, "tokens": 1}), flush=True)
time.sleep(60)
PY
chmod +x hold-trainer
if [[ $(uname -s) == Linux ]]; then
  echo "An upgrade can unlink the running server before it launches its next trainer"
  cp "$(dirname "$grad_bin")/grad-server" "$work/server-before-upgrade"
  GRAD_SMOKE_SERVER="$work/server-before-upgrade" GRAD_SMOKE_PYTHON="$work/hold-trainer" grad_cli projects create smoke
  rm "$work/server-before-upgrade"
else
  GRAD_SMOKE_PYTHON="$work/hold-trainer" grad_cli projects create smoke
fi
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
echo "A temporary SQLite failure must not terminate training or lose a metric"
python3 - "$native/workspace.sqlite3" <<'PY'
import sqlite3, sys
with sqlite3.connect(sys.argv[1]) as db:
    db.execute("""CREATE TRIGGER reject_metric BEFORE INSERT ON events
        WHEN json_extract(NEW.body, '$.type') = 'metric'
        BEGIN SELECT RAISE(ABORT, 'temporary failure'); END""")
PY
grad_cli train --dataset tiny --model test/tiny-qwen3 --recipe sft --name first
wait_for_snapshot first
if grad_cli --json ui --stop 2> stop.json; then
  echo "Stopping a live trainer should require --force" >&2
  exit 1
fi
python3 -c 'import json; assert json.load(open("stop.json"))["error"]["code"]=="workspace_busy"'
python3 - "$native" <<'PY'
import sqlite3, sys, time
from pathlib import Path
root = Path(sys.argv[1])
def wait_for(predicate):
    for _ in range(150):
        if predicate():
            return
        time.sleep(0.1)
    raise AssertionError("Metric write did not fail and recover as expected")
wait_for(lambda: "Local training queue paused" in (root / "grad-server.log").read_text())
with sqlite3.connect(root / "workspace.sqlite3") as db:
    db.execute("DROP TRIGGER reject_metric")
    wait_for(lambda: db.execute("SELECT COUNT(*) FROM events WHERE json_extract(body, '$.type')='metric'").fetchone() == (1,))
PY
grad_cli train --dataset tiny --model test/tiny-qwen3 --recipe sft --name second
grad_cli --json runs inspect second > queued.json
python3 -c 'import json; assert json.load(open("queued.json"))["data"]["status"] == "queued"'
grad_cli datasets push tiny ./example.jsonl
grad_cli runs cancel first
wait_for_snapshot second
grad_cli runs cancel second
echo "Killing the workspace must release the device before queued training resumes"
grad_cli datasets push held ./tiny.jsonl
grad_cli train --dataset held --model test/tiny-qwen3 --recipe sft --name interrupted
wait_for_snapshot interrupted
grad_cli train --dataset held --model test/tiny-qwen3 --recipe sft --name pending
signal_workspace crash
GRAD_SMOKE_PYTHON="$work/hold-trainer" grad_cli --json runs inspect interrupted > interrupted.json
wait_for_snapshot pending
assert_interrupted() {
  python3 - "$1" <<'PY'
import json, os, sys, time
from pathlib import Path
name = sys.argv[1]
assert json.loads(Path(name + ".json").read_text())["data"]["status"] == "failed"
pid = int((Path.home() / (name + ".pid")).read_text())
for _ in range(100):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        break
    time.sleep(0.05)
else:
    raise AssertionError("Previous trainer still alive after recovery")
PY
}
assert_interrupted interrupted
echo "Interrupting the API process group must also stop its trainer"
signal_workspace group
grad_cli --json runs inspect pending > pending.json
assert_interrupted pending
grad_cli --json runs inspect first > cancelled.json
python3 -c 'import json; assert json.load(open("cancelled.json"))["data"]["status"] == "cancelled"'
if [[ ${GRAD_SMOKE_TRAIN:-0} == 1 ]]; then
  echo "Run the actual CPU trainer, follow events, restart and verify the resulting bundle"
  grad_cli datasets push real ./tiny.jsonl
  grad_cli train --dataset real --model test/tiny-qwen3 --recipe sft --project smoke --name smoke --wait --timeout 600
  grad_cli ui --stop
  grad_cli --json runs inspect smoke > run.json
  grad_cli --json runs metrics smoke > metrics.json
  grad_cli --json artifacts get smoke@latest > artifact.json
  grad_cli --json models get smoke --local > trained.json
  grad_cli artifacts download smoke@latest --output ./adapter
  python3 - <<'PY'
import json
from pathlib import Path
run = json.loads(Path("run.json").read_text())["data"]
assert run["status"] == "completed" and run["artifact_id"].startswith("smoke@")
assert run["project_id"] and run["dataset_version"] == 1
trained = json.loads(Path("trained.json").read_text())["data"]
assert trained["id"] == run["artifact_id"] and trained["size_bytes"] > 0 and trained["selected"]
assert run["current_step"] == run["total_steps"] > 0
assert json.loads(Path("metrics.json").read_text())["data"]["data"][-1]["step"] == run["total_steps"]
assert json.loads(Path("artifact.json").read_text())["data"]["manifest"] == json.loads(Path("adapter/manifest.json").read_text())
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
# The two releases share the lock, metadata and shutdown protocol. Use the
# bundled server in the old location to exercise that contract without Postgres.
python3 - "$grad_bin" <<'PY'
import hashlib, json, os, secrets, socket, subprocess, sys, time, urllib.request
from pathlib import Path
path = Path(os.environ["XDG_CONFIG_HOME"]) / "gradiated/config.json"
root = Path(os.environ["XDG_DATA_HOME"]) / "gradiated/local/native"
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{sock.getsockname()[1]}"
previous = {"base_url": url, "api_key": "custom_" + secrets.token_hex(24),
            "secrets_key": secrets.token_hex(32)}
path.write_text(json.dumps({"profiles": {"local": previous, "local-postgres": {"base_url": "https://example.org"}}}))
path.chmod(0o600)
env = {k: os.environ[k] for k in ("PATH", "HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "LLVM_PROFILE_FILE") if k in os.environ}
env.update(PORT=url.rsplit(":", 1)[1], GRAD_STORAGE_DIR=str(root), DO_NOT_TRACK="1",
           ADMIN_API_KEY_HASH=hashlib.sha256(previous["api_key"].encode()).hexdigest())
grad = Path(sys.argv[1])
server = subprocess.Popen([grad.with_name("grad-server"), "local"], env=env)
try:
    for _ in range(200):
        try:
            urllib.request.urlopen(url + "/health/ready", timeout=1).close()
            break
        except OSError:
            time.sleep(0.05)
    else:
        raise AssertionError("Legacy server fixture did not start")
    subprocess.run([grad, "--profile", "local", "datasets", "create", "legacy"], env=env, check=True)
    assert json.loads(path.read_text())["profiles"]["local"] == previous
    # A separate config can be running SQLite during a legacy export.
    current = dict(env, XDG_CONFIG_HOME=str(Path.home() / "current-config"))
    try:
        subprocess.run([grad, "--profile", "local", "runs", "list"], env=current, check=True)
        state = json.loads((root.parent / "workspace/server.json").read_text())
        # Legacy servers cannot perform the idle check.
        metadata = root / "server.json"
        old_state = json.loads(metadata.read_text())
        old_state.pop("guarded_stop", None)
        metadata.write_text(json.dumps(old_state))
        stop = [grad, "--profile", "local", "ui", "--stop"]
        refused = subprocess.run(stop, env=env, capture_output=True)
        assert refused.returncode and b"--force" in refused.stderr
        assert server.poll() is None
        subprocess.run([*stop, "--force"], env=env, check=True)
        assert Path(state["socket"]).is_socket(), "Stopped the unrelated SQLite workspace"
        assert server.wait(timeout=10) == 0
    finally:
        subprocess.run([grad, "ui", "--stop"], env=current, check=True)
finally:
    if server.poll() is None:
        server.kill()
        server.wait()
PY
grad_cli --profile local --json runs list > upgraded.json
python3 - <<'PY'
import json, os
from pathlib import Path
path = Path(os.environ["XDG_CONFIG_HOME"]) / "gradiated/config.json"
profiles = json.loads(path.read_text())["profiles"]
assert profiles["local-postgres"]["base_url"] == "https://example.org"
assert profiles["local-postgres-2"]["secrets_key"]
assert profiles["local-postgres-2"]["base_url"] != profiles["local"]["base_url"]
assert profiles["local-postgres-2"]["api_key"] != profiles["local"]["api_key"]
assert profiles["local"]["workspace"] == "sqlite"
assert json.loads(Path("upgraded.json").read_text())["data"]["data"] == []
PY
test "$(cat "$XDG_DATA_HOME/gradiated/local/native/sentinel")" = previous
echo "SQLite workspace smoke test passed"
