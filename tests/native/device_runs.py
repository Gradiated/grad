"""Real CPU SFT -> workspace -> second CLI. Use a disposable empty Postgres database.

Set GRAD_TEST_DATABASE_URL and build grad-cli + grad-server. Use --tiny for local test weights. The --tiny --drop scenario also needs psql.
Run python3 tests/native/device_runs.py [--drop | --cancel | --registered | --historical] [--cache target/inference-assets].
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
import time
import urllib.request

from inference import MODEL, ROOT, seed


def exercise(home, args):
    import fcntl

    key = secrets.token_hex(32)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    base = {k: os.environ[k] for k in ("PATH", "HOME", "GRAD_MODEL_PATHS", "UV_CACHE_DIR", "GRAD_WORKER_ENV_DIR") if k in os.environ}
    base.update(GRAD_TRAINER_DEVICE="cpu", OMP_NUM_THREADS="5", DO_NOT_TRACK="1")
    server = args.bin / "grad-server"
    env = dict(base, DATABASE_URL=os.environ["GRAD_TEST_DATABASE_URL"], HOST="127.0.0.1", PORT=str(port),
               GRAD_STORAGE_DIR=str(home / "storage"), ADMIN_API_KEY_HASH=hashlib.sha256(key.encode()).hexdigest(),
               GRAD_PUBLIC_URL=url, GRAD_DEV_MODELS="1" if args.tiny else "0", GRAD_LOCAL_WORKER="1", SHUTDOWN_DRAIN_SECONDS="0")
    subprocess.run([server, "migrate"], env=env, check=True)

    def cli(*command, user="laptop", background=False, expect_error=None, expect_warning=None):
        directory = home / user
        directory.mkdir(exist_ok=True)
        settings = dict(base, XDG_CONFIG_HOME=str(directory / "config"), XDG_DATA_HOME=str(directory / "data"))
        cmd = [args.bin / "grad", "--json", *command]
        if background:
            return subprocess.Popen(cmd, cwd=directory, env=settings, stdout=subprocess.PIPE, text=True)
        login = command[0] == "login"
        result = subprocess.run(cmd, cwd=directory, env=settings, input=key+"\n" if login else "",
                                capture_output=True, text=True, timeout=300)
        if expect_error:
            assert result.returncode and expect_error in result.stderr, result.stderr[-500:]
            return
        if result.returncode:
            if login:
                raise RuntimeError("Login failed")
            raise RuntimeError(result.stderr[-500:])
        reply = json.loads(result.stdout)
        if expect_warning:
            assert any(expect_warning in w for w in reply.get("warnings", []))
        if command == ("runs", "list") and not expect_warning:
            assert not any("Workspace delivery pending" in w or "to verify the final step" in w
                           for w in reply.get("warnings", []))
        return reply["data"]

    def metric(row):
        point = json.loads(row)
        result = {k: point[k] for k in ("step", "tokens", "loss", "lr", "eval_loss", "tokens_per_sec")
                  if point.get(k) is not None}
        if (value := (point.get("eval_metrics") or {}).get("eval_loss")) is not None:
            result.setdefault("eval_loss", value)
        return result

    def report_steps(report, *rows):
        batch = dict(report, metrics=list(map(metric, rows)))
        request = urllib.request.Request(url + "/v1/device-runs", json.dumps(batch).encode(),
                                         {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(request, timeout=5) as response:
            assert json.load(response)["offset"] == report["offset"] + len(rows)

    def start():
        process = subprocess.Popen([server], env=env, cwd=home)
        for _ in range(100):
            if process.poll() is not None:
                raise RuntimeError("Server exited")
            try:
                with urllib.request.urlopen(url + "/health/live", timeout=1):
                    return process
            except OSError:
                time.sleep(.1)
        process.terminate()
        process.wait(timeout=45)
        raise TimeoutError("Server startup")

    def stop():
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=45)

    process = start()
    training = None
    try:
        (home / "laptop").mkdir()
        for user in (("observer",) if args.historical else ("laptop", "observer")):
            cli("login", "--base-url", url, "--api-key-stdin", user=user)
        device = home / "laptop"
        with (device / "flowers.jsonl").open("w") as out:
            for i in range(14):
                print(json.dumps({"messages": [
                    {"role": "user", "content": f"Private flower {i}"},
                    {"role": "assistant", "content": "Rose rose rose"},
                ]}), file=out)
        train = ("train", "--compute", "local", "--name", "flowers", "--recipe", "sft",
                 "--batch-size", "4", "--epochs", "1", "--model", "test/tiny-qwen3" if args.tiny else MODEL, "--dataset", "flowers.jsonl")
        if args.historical:
            cli(*train)
            original, = (device / ".grad/runs").glob("run_*")
            cli("login", "--base-url", url, "--api-key-stdin")
            assert not cli("runs", "list", user="observer")["data"]
            command = ("runs", "import", str(original))
            preview = cli(*command)
            assert not preview["submitted"] and not preview["dataset"]
            assert "Private flower" not in json.dumps(preview)
            assert not cli("runs", "list", user="observer")["data"]
            if args.tiny:
                # A damaged metric must not strand a valid model. Keep the
                # normal import strict, then explicitly salvage the same run.
                log = original / "metrics.jsonl"
                rows = log.read_bytes().splitlines(keepends=True)
                log.write_bytes(rows[0] + b"bad\n" + b"".join(rows[2:]) + b'{"step":')
                cli(*command, "--yes", expect_error="--discard-unsynced-metrics")
                run_id = preview["run_id"]
                # Even an empty terminal report binds the project before
                # model transfer. A retry cannot name a different project.
                journal = device / "data/gradiated/local/device-reports" / run_id / "state.json"
                pending = journal.read_bytes()
                journal.write_text(json.dumps(dict(json.loads(pending), recovery={"reconciling": []})))
                cli(*command, "--yes", expect_error=f"grad runs sync {run_id}")
                journal.write_text(json.dumps(dict(json.loads(pending), recovery="salvaged")))
                cli(*command, "--yes", "--project", "elsewhere", expect_error="already pending")
                journal.write_bytes(pending)
                sync = ("runs", "sync", run_id, "--discard-unsynced-metrics")
                bundle = original / "artifact.grad.tar.gz"
                held = bundle.rename(home / "model-backup")
                bundle.write_bytes(b"unrelated")
                # A second import with different weights cannot target this
                # run, even if its owner, source directory and metrics match.
                assert cli(*command)["run_id"] != run_id
                cli(*sync, expect_error="run_unavailable")
                cli("runs", "get", run_id, user="observer", expect_error="not_found")
                held.rename(bundle)
                assert cli(*sync)["delivered"] == 1
                points = cli("runs", "metrics", run_id, user="observer")["data"]
                assert [p["step"] for p in points] == [json.loads(row)["step"] for row in rows[:1] + rows[2:]]
                log.write_bytes(b"".join(rows))
                sent = cli(*command, "--yes")
            else:
                sent = cli(*command, "--yes")
                assert sent["model_import_id"]
            assert sent["run_id"] == preview["run_id"]
            assert cli(*command, "--yes")["run_id"] == sent["run_id"]
            for _ in range(90):
                run = cli("runs", "get", sent["run_id"], user="observer")
                if run.get("artifact_id"):
                    break
                time.sleep(1)
            assert run["artifact_id"] and run["status"] == "completed"
            assert len(cli("runs", "list", user="observer")["data"]) == 1
            print("Verified explicit import, preview and replay", run["artifact_id"])
            return
        if args.registered:
            name = "lab-gpu"
            # Reject a hidden GPU before registering a machine or installing
            # any runtime. The CPU worker below can then use the same name.
            base["CUDA_VISIBLE_DEVICES"] = "-1"
            cli("worker", "start", "--name", name, "--device", "cuda", "--detach",
                user="observer", expect_error="Cannot use training device")
            assert not cli("worker", "list")["data"]
            train = (*train[:2], name, *train[3:])
            plan = cli(*train, "--plan")
            assert plan["estimated_cost_usd"] == 0 and not plan["input"]["uploaded"]
            start_args = ("worker", "start", "--name", name, "--detach", "--device", "cpu")
            # A local inference session may occupy the GPU at startup. The
            # worker must still acknowledge readiness without a remote claim.
            def wait_for_exit(worker_lock):
                with worker_lock.open("ab") as lease:
                    for _ in range(150):
                        try:
                            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            return
                        except BlockingIOError:
                            time.sleep(.1)
                raise RuntimeError("Worker still running after shutdown")

            lock = home / "observer/data/gradiated/local/inference-v2/performance.lock"
            lock.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            # A foreground worker must release its registration even when
            # the launcher disappears without forwarding a shutdown signal.
            foreground = cli("worker", "start", "--name", "probe", "--device", "cpu",
                             user="observer", background=True)
            try:
                for _ in range(120):
                    assert foreground.poll() is None
                    if any(w.get("last_seen_at") for w in cli("worker", "list")["data"]):
                        break
                    time.sleep(.5)
                else:
                    raise RuntimeError("Foreground worker did not poll")
                foreground.kill()
                foreground.wait(timeout=10)
                worker_lock, = (lock.parent.parent / "workers").glob("*/jobs/worker.lock")
                wait_for_exit(worker_lock)
            finally:
                if foreground.poll() is None:
                    foreground.kill()
                    foreground.wait(timeout=10)
                cli("worker", "revoke", "probe")
            try:
                with lock.open("ab") as held:
                    fcntl.flock(held, fcntl.LOCK_SH)
                    started = cli(*start_args, user="observer")
                    assert not cli("worker", "list")["data"][0].get("last_seen_at")
                cli(*start_args, user="observer", expect_error="already running on this machine")
                assert cli("worker", "list")["data"][0]["id"] == started["worker"]["id"]
                assert [v["name"] for v in cli("compute", "list")] == ["local", name]
                key = secrets.token_hex(16)
                submitted = cli(*train, "--idempotency-key", key)
                again = cli(*train, "--idempotency-key", key)
                assert submitted["id"] == again["id"]
                assert all("Local training on" not in msg for msg in submitted.get("warnings", []))
                drained = False
                for _ in range(150):
                    state = cli("runs", "get", submitted["id"])
                    # The live CLI fixture holds a claim to test active_run_id.
                    # Real tiny training can finish between these polls.
                    if not drained and state["status"] in ("running", "completed"):
                        cli("worker", "drain", name, user="observer")
                        drained = True
                    if state["status"] not in ("running", "queued", "completed") or state.get("artifact_id"):
                        break
                    time.sleep(1)
                assert state["compute"] == name and state["cost_usd"] == 0
                assert state["status"] == "completed" and state["artifact_id"], state["status"]
                assert drained
                metrics = cli("runs", "metrics", submitted["id"])["data"]
                assert [p["step"] for p in metrics] == list(range(1, state["current_step"] + 1))
                assert not cli("worker", "list")["data"][0].get("active_run_id")
                for _ in range(100):
                    if "Drained private machine." in Path(started["log"]).read_text():
                        break
                    time.sleep(.1)
                else:
                    raise RuntimeError("The worker did not drain")
                wait_for_exit(Path(started["log"]).parent / "jobs/worker.lock")
                # Simulate a cleared package cache without touching the user's cache.
                base.update(UV_CACHE_DIR=str(home / "empty-cache"), UV_OFFLINE="1")
                restarted = cli(*start_args, user="observer")
                assert restarted["worker"]["id"] == started["worker"]["id"]
                artifact = cli("artifacts", "get", state["artifact_id"])
                assert artifact["run_id"] == submitted["id"]
                print("Verified private training", submitted["id"], artifact["size_bytes"], "bytes")
            finally:
                cli("worker", "revoke", name)
                assert not cli("worker", "list")["data"]
                # Keep the API up until the detached process observes revocation.
                for path in (lock.parent.parent / "workers").glob("*/jobs/worker.lock"):
                    wait_for_exit(path)
            return
        plan = cli(*train, "--plan")
        assert plan["sharing"]["dataset"] is False and plan["sharing"]["model"] is True
        assert not (device / ".grad/runs").exists()
        # A tiny run can finish before the first periodic report. Start it
        # disconnected to exercise replay independently of machine speed.
        offline = args.drop and args.tiny
        if offline:
            stop()
        training = cli(*train, background=True)
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            runs = list((device / ".grad/runs").glob("run_*"))
            if runs:
                run_id = runs[0].name
                if offline:
                    break
                try:
                    state = cli("runs", "get", run_id, user="observer")
                except RuntimeError as err:
                    if "not_found" not in str(err):
                        raise
                else:
                    assert state["compute"] == "local" and state["status"] == "running"
                    break
            if training.poll() is not None and not offline:
                raise AssertionError("Training exited before reporting progress")
            time.sleep(.3)
        else:
            raise AssertionError("No progress visible during training")
        if args.drop and not offline:
            stop()
        if args.cancel:
            assert cli("runs", "cancel", run_id, user="observer")["cancel_requested"]
        stdout, _ = training.communicate(timeout=300)
        if args.drop:
            assert not json.loads(stdout)["data"]["sharing"]["delivered"]
            # Replay a delivery journal from before separate checkpoint
            # grants. The current login must still authorize the upload.
            journal = device / "data/gradiated/local/device-reports" / run_id / "state.json"
            saved = json.loads(journal.read_text())
            process = start()
            original = device / ".grad/runs" / run_id
            evidence = journal.parent / "records.sha256"
            assert evidence.read_text() == (original / "records.sha256").read_text()
            # Simulate the legacy receipt below without independent evidence.
            evidence.unlink()
            if offline:
                # The real terminal journal can finish status and metrics
                # without reading the adapter or transferring checkpoints.
                adapter = original / "artifact.grad.tar.gz"
                held = adapter.rename(home / "pending-model")
                cli("runs", "list", expect_warning="Workspace delivery pending")
                remote = cli("runs", "get", run_id, user="observer")
                assert remote["status"] == "completed" and remote["current_step"] == saved["final_step"]
                assert not remote.get("artifact_id") and journal.exists()
                assert not cli("runs", "checkpoints", run_id, user="observer")["data"]
                cli("runs", "sync", run_id, expect_error="run_unavailable")
                legacy = json.loads(journal.read_text())
                del legacy["final_step"]
                journal.write_text(json.dumps(legacy))
                # A failed JSON listing never prints its queued warnings.
                cli("runs", "list", "--project", "missing", expect_error="not found in this workspace")
                assert not (journal.parent / "step-notice").exists()
                # Lost terminal ACK. The server rejects replay as running,
                # but the user still needs the specific recovery command.
                behind = dict(legacy, position=0, report=dict(legacy["report"], offset=0))
                journal.write_text(json.dumps(behind))
                cli("runs", "list", expect_warning=f"grad runs sync {run_id} to verify the final step")
                assert json.loads(journal.read_text()) == behind
                journal.write_text(json.dumps(legacy))
                cli("runs", "list")  # The same receipt should only prompt once.
                cli("runs", "sync", run_id, expect_error="Restore the original run directory")
                held.rename(adapter)
            assert saved["owner"].pop("checkpoints") and saved["owner"]["models"]
            assert list(journal.parent.glob("*.recovery"))
            # Simulate the CLI disappearing before it saves the terminal
            # result, then a temporarily disconnected training volume.
            actual_step = saved.pop("final_step", None)
            assert saved.pop("final_bytes") == (original / "metrics.jsonl").stat().st_size
            saved["report"]["status"] = "running"
            saved["bundle_sha"] = None
            journal.write_text(json.dumps(saved))
            moved = original.rename(home / "unmounted")
            cli("runs", "sync", expect_error="private backup outside device-reports")
            assert json.loads(journal.read_text()) == saved
            if offline:
                # A disconnected volume can still contain unsent metrics. Cover
                # a lost first ACK and a cancellation with a saved cursor.
                with (moved / "metrics.jsonl").open("rb") as log:
                    first_row = log.readline()
                for outcome in ("failed", "cancelled"):
                    terminal = json.loads(journal.read_text())
                    terminal_id = "run_" + secrets.token_hex(12)
                    report = terminal["report"]
                    report.update(run_id=terminal_id, status="running", offset=0,
                                  dataset_sha256=(moved / "records.sha256").read_text())
                    report_steps(report, first_row)
                    report["status"] = outcome
                    report["offset"] = 1 if outcome == "cancelled" else 0
                    terminal["position"] = len(first_row) if report["offset"] else 0
                    queue = journal.parent.parent / terminal_id
                    queue.mkdir()
                    state_file = queue / "state.json"
                    state_file.write_text(json.dumps(terminal))
                    cli("runs", "list", expect_warning="Workspace delivery pending")
                    cli("runs", "sync", terminal_id, expect_error="run_unavailable")
                    assert json.loads(state_file.read_text()) == terminal
                    remote = cli("runs", "get", terminal_id, user="observer")
                    assert remote["status"] == "running" and remote["current_step"] == 1
                    moved.rename(original)
                    log_path = original / "metrics.jsonl"
                    full_log = log_path.read_bytes()
                    if outcome == "cancelled":
                        terminal["final_bytes"] = len(full_log)
                        state_file.write_text(json.dumps(terminal))
                        log_path.write_bytes(full_log + first_row)
                        cli("runs", "sync", terminal_id, "--discard-unsynced-metrics",
                            expect_error="exceeds the trainer")
                        assert json.loads(state_file.read_text()) == terminal
                        log_path.write_bytes(first_row)
                        cli("runs", "sync", terminal_id, expect_error="metrics.jsonl")
                    else:
                        log_path.write_bytes(first_row + b'{"step":')
                        cli("runs", "sync", terminal_id, expect_error="--discard-unsynced-metrics")
                    cli("runs", "list", expect_warning="Workspace delivery pending")
                    assert cli("runs", "get", terminal_id, user="observer")["status"] == "running"
                    if outcome == "failed":
                        # Without a trainer-recorded boundary the torn row is
                        # ambiguous. Prompt once, then leave ordinary listings quiet.
                        journal.rename(home / "pending")
                        cli("runs", "list")
                        (home / "pending").rename(journal)
                    else:
                        # An unavailable workspace must not look like a missing
                        # run or turn a status check into a discard prompt.
                        stop()
                        cli("runs", "sync", terminal_id, expect_error="connection_error")
                        cli("runs", "sync", terminal_id, "--discard-unsynced-metrics", expect_error="connection_error")
                        assert json.loads(state_file.read_text()) == terminal
                        process = start()
                    # Same byte length, but an interior row is corrupt. A retry
                    # after repair must still be able to deliver every point.
                    rows = full_log.splitlines(keepends=True)
                    assert len(rows) >= 3
                    log_path.write_bytes(rows[0] + b"\xff" + rows[1][1:] + b"".join(rows[2:]))
                    cli("runs", "sync", terminal_id, expect_error="corrupt")
                    assert json.loads(state_file.read_text()) == terminal
                    assert cli("runs", "get", terminal_id, user="observer")["status"] == "running"
                    log_path.write_bytes(full_log)
                    assert cli("runs", "sync", terminal_id.upper())["delivered"] == 1
                    remote = cli("runs", "get", terminal_id, user="observer")
                    assert remote["status"] == outcome and remote["current_step"] == actual_step > 1
                    points = cli("runs", "metrics", terminal_id, user="observer")["data"]
                    assert [p["step"] for p in points] == [json.loads(row)["step"] for row in rows]
                    assert not queue.exists()
                    original.rename(moved)
                # A known boundary permits background delivery past a malformed tail.
                journal.rename(home / "pending")
                moved.rename(original)
                log_path.write_bytes(full_log + b"broken\n")
                automatic = dict(terminal, final_bytes=log_path.stat().st_size, backed_up_step=actual_step, position=0)
                auto_id = "run_" + secrets.token_hex(12)
                automatic["report"] = dict(report, run_id=auto_id, offset=0, status="failed")
                queue = journal.parent.parent / auto_id
                queue.mkdir()
                (queue / "state.json").write_text(json.dumps(automatic))
                cli("runs", "list")
                assert not queue.exists()
                assert cli("runs", "get", auto_id, user="observer")["current_step"] == actual_step
                log_path.write_bytes(full_log)
                original.rename(moved)
                (home / "pending").rename(journal)
                # A permanent deletion needs an explicit single-run decision.
                # Preserve the first row despite its lost ACK and back up the checkpoint.
                discard = "--discard-unsynced-metrics"
                cli("runs", "sync", discard, expect_error="RUN_ID")
                cli("runs", "sync", run_id, discard, expect_error="leaves the workspace run open")
                deleted_id = "run_" + secrets.token_hex(12)
                queue = journal.parent.parent / deleted_id
                queue.mkdir()
                archive, repair = list(journal.parent.glob("*.recovery"))[:2]
                (queue / archive.name).hardlink_to(archive)
                (queue / repair.name).write_bytes(b"damaged")
                report.update(run_id=deleted_id, status="running", offset=0)
                report_steps(report, first_row)
                report.update(status="failed", dataset_sha256="")
                terminal["position"] = 0
                # A disconnected, unbound receipt stays quiet during listings.
                # Explicit sync must preserve the specific recovery hint.
                journal.rename(home / "pending")
                stale_receipt = queue / "unstarted.json"
                stale_receipt.write_text(json.dumps(terminal))
                cli("runs", "sync", deleted_id, discard, expect_error="Restore this interrupted run")
                (queue / "state.json").write_text(json.dumps(terminal))
                cli("runs", "list")
                cli("runs", "sync", expect_error=discard)
                cli("runs", "sync", deleted_id, expect_error=discard)
                (home / "pending").rename(journal)
                # Interrupted promotion left both receipts and a torn fingerprint.
                (queue / "records.sha256").write_bytes(b"01234567\xff")
                fingerprint = (moved / "records.sha256").read_text()
                cli("runs", "sync", deleted_id, discard, "--dataset-sha256", fingerprint,
                    expect_error="cannot be used")
                cli("runs", "sync", deleted_id, discard, expect_error="Checkpoint changed before backup")
                assert not stale_receipt.exists() and not (queue / archive.name).exists()
                assert json.loads((queue / "state.json").read_text())["report"]["dataset_sha256"] == fingerprint
                (queue / repair.name).unlink()
                (queue / repair.name).hardlink_to(repair)
                assert cli("runs", "sync", deleted_id, discard)["delivered"] == 1
                remote = cli("runs", "get", deleted_id, user="observer")
                assert remote["status"] == "failed" and remote["current_step"] == 1
                assert cli("runs", "checkpoints", deleted_id, user="observer")["data"]
                assert not queue.exists()
            moved.rename(original)
            # A killed launch without a snapshot must not poison future syncs.
            stalled = journal.parent.parent / "unstarted"
            stalled.mkdir()
            (stalled / "delivery.lock").mkdir()
            stale = json.loads(journal.read_text())
            stale["directory"] = str(home / "not-started")
            stale["report"]["dataset_sha256"] = ""
            (stalled / "state.json").write_text(json.dumps(stale))
            # A broken lock is actionable on explicit sync only. Avoid
            # flushing the healthy journal until its legacy replay below.
            journal.rename(home / "pending")
            cli("runs", "list")
            cli("runs", "sync", expect_error="delivery_lock")
            (stalled / "delivery.lock").rmdir()
            (stalled / "state.json").write_text("{")
            cli("runs", "list")
            cli("runs", "sync", expect_error="invalid_delivery")
            assert (stalled / "state.json").read_text() == "{"
            (stalled / "state.json").write_text(json.dumps(stale))
            (home / "pending").rename(journal)
            # An older CLI parked missing snapshots under this name.
            saved["report"]["dataset_sha256"] = ""
            journal.write_text(json.dumps(saved))
            # A surviving trainer can still rotate checkpoints after the
            # launcher dies. Sync must skip the run before reading archives.
            with (original / ".run.lock").open("ab") as active:
                fcntl.flock(active, fcntl.LOCK_EX)
                rotating = journal.parent / ("999999-" + "0" * 64 + ".recovery")
                rotating.write_bytes(b"unfinished")
                assert cli("runs", "sync")["delivered"] == 0
                assert json.loads(journal.read_text()) == saved
                rotating.unlink()
            # A current journal can also predate the first metric report.
            # Neither automatic nor explicit replay may adopt the wrong data.
            fingerprint = original / "records.sha256"
            expected = fingerprint.read_text()
            fingerprint.write_text("0" * 64)
            cli("runs", "list")
            assert json.loads(journal.read_text()) == saved
            cli("runs", "sync", expect_error="run_unavailable")
            assert json.loads(journal.read_text()) == saved
            fingerprint.write_text(expected)
            # The trainer saved its digest before the CLI recorded completion.
            # Restoring the dataset first must never publish a failed run.
            adapter = original / "artifact.grad.tar.gz"
            held = adapter.rename(home / "pending-adapter")
            cli("runs", "list")
            assert cli("runs", "sync")["delivered"] == 0
            assert json.loads(journal.read_text()) == saved
            held.rename(adapter)
            parked = journal.rename(journal.with_name("unstarted.json"))
            receipt = parked.parent / "bundle.sha256"
            digest = receipt.read_text()
            # Automatic replay must skip this receipt without touching the
            # training volume. A symlink loop fails even when tested as root.
            lock = original / ".run.lock"
            lock.unlink()
            lock.symlink_to(lock.name)
            cli("runs", "list")
            cli("runs", "sync", expect_error="run_unavailable")
            assert parked.exists() and not journal.exists()
            lock.unlink()
            lock.touch()
            # A saved adapter proves the run started. Explicit sync should
            # identify missing inputs and keep the receipt for a later retry.
            removed = fingerprint.rename(home / "missing-fingerprint")
            cli("runs", "list")
            cli("runs", "sync", expect_error="records.sha256")
            assert parked.exists() and receipt.read_text() == digest
            removed.rename(fingerprint)
            # A matching adapter does not prove that the restored dataset
            # belongs to this run. The checkpoint retains the original digest.
            fingerprint.write_text("0" * 64)
            cli("runs", "sync", expect_error="run_unavailable")
            assert parked.exists() and not journal.exists()
            fingerprint.write_text(expected)
            receipt.unlink()
            assert cli("runs", "sync")["delivered"] == 0 and parked.exists()
            if offline:
                # A second interrupted launch only reached its first checkpoint.
                # A different snapshot at the same path must not be reported.
                failed_id = "run_" + secrets.token_hex(12)
                interrupted = original.parent / failed_id
                interrupted.mkdir()
                snapshots = interrupted / "records.sha256"
                queue = parked.parent.parent / failed_id
                queue.mkdir()
                # Also recover when a cleanup tool removed the lock file.
                archives = sorted(parked.parent.glob("*.recovery"), key=lambda p: int(p.name.split("-")[0]))
                archive, newest = archives[0], archives[-1]
                assert archive.name.split("-")[0] != newest.name.split("-")[0]
                (queue / archive.name).hardlink_to(archive)
                partial = json.loads(parked.read_text())
                partial["directory"] = str(interrupted)
                partial["report"]["run_id"] = failed_id
                (queue / "unstarted.json").write_text(json.dumps(partial))
                assert cli("runs", "sync", expect_warning=str(interrupted))["delivered"] == 0
                assert (queue / "delivery.lock").is_file()
                snapshots.write_text("0" * 64)
                cli("runs", "sync", expect_error="run_unavailable")
                snapshots.write_text((original / "records.sha256").read_text())
                cli("runs", "list")
                assert (queue / "unstarted.json").exists()
                # A checkpoint proves the trainer reached at least its saved step.
                # A restored fingerprint alone must not close the workspace cursor.
                restored_log = interrupted / "metrics.jsonl"
                for log in (None, b""):
                    if log is not None:
                        restored_log.write_bytes(log)
                    cli("runs", "sync", failed_id, expect_error="metrics.jsonl")
                    assert json.loads((queue / "unstarted.json").read_text()) == partial
                    cli("runs", "get", failed_id, user="observer", expect_error="not_found")
                # A restore stopped just past a valid checkpoint must stay pending.
                rows = (original / "metrics.jsonl").read_bytes().splitlines(keepends=True)
                first_step = int(archive.name.split("-")[0])
                restored_log.write_bytes(b"".join(rows[:first_step]) + rows[first_step][:5])
                cli("runs", "sync", failed_id, expect_error="--discard-unsynced-metrics")
                assert json.loads((queue / "unstarted.json").read_text()) == partial
                cli("runs", "get", failed_id, user="observer", expect_error="not_found")
                # A crash can tear the next row after the last complete checkpoint.
                restored_log.write_bytes((original / "metrics.jsonl").read_bytes() + b'broken\n{"step":')
                # A damaged newer archive must not block a verified older one.
                # Even a torn outbox fingerprint can be recovered from the
                # intact checkpoint. The run directory alone is never trusted.
                (queue / "records.sha256").write_text(expected[:7])
                damaged = queue / newest.name
                damaged.write_bytes(b"truncated")
                cli("runs", "sync", failed_id, "--discard-unsynced-metrics", expect_error="Checkpoint changed before backup")
                assert json.loads((queue / "state.json").read_text())["recovery"] == "salvaged"
                # Once the server accepted the terminal report, restoring a
                # longer log must not prevent the remaining checkpoint upload.
                restored_log.write_bytes(restored_log.read_bytes() + b'123}\n')
                assert not (queue / archive.name).exists() and damaged.exists()
                fallback, = cli("runs", "checkpoints", failed_id)["data"]
                assert fallback["final"] and not fallback.get("expires_at")
                damaged.unlink()
                damaged.hardlink_to(newest)
                assert cli("runs", "sync", expect_warning="not-started")["delivered"] == 1
                restored = cli("runs", "get", failed_id)
                assert restored["status"] == "failed" and restored["current_step"] == actual_step
                older, repaired = sorted(cli("runs", "checkpoints", failed_id)["data"], key=lambda row: row["step"])
                assert older["expires_at"] and not older["final"]
                assert repaired["final"] and not repaired.get("expires_at")
                # Recovery must start at the beginning even when the saved
                # cursor falls inside a row after the log was restored.
                for legacy in (False, True):
                    retry_id = "run_" + secrets.token_hex(12)
                    queue = parked.parent.parent / retry_id
                    queue.mkdir()
                    retry = dict(partial, directory=str(original), position=sum(map(len, rows[:2])))
                    retry["report"] = dict(partial["report"], status="completed", run_id=retry_id,
                                           dataset_sha256=expected, offset=0)
                    report_steps(dict(retry["report"], status="running"), *rows[:2])
                    retry["report"]["offset"] = 2
                    if not legacy:
                        retry.update(final_step=actual_step, final_bytes=sum(map(len, rows)))
                    (queue / "state.json").write_text(json.dumps(retry))
                    log = original / "metrics.jsonl"
                    shortened = b"bad\n" + b"".join(rows[1:])
                    beyond = (json.dumps(dict(json.loads(rows[-1]), step=actual_step + 1)) + "\n").encode()
                    log.write_bytes(shortened + beyond)
                    cli("runs", "sync", retry_id, discard, expect_error="trainer")
                    assert cli("runs", "get", retry_id, user="observer")["current_step"] == 2
                    if legacy:
                        extra = (json.dumps(dict(json.loads(rows[0]), step=0)) + "\n").encode()
                        log.write_bytes(rows[0] + extra + b"".join(rows[1:]))
                        cli("runs", "sync", retry_id, discard, expect_error="conflict")
                        changed = dict(json.loads(rows[0]), loss=42.0)
                        log.write_bytes((json.dumps(changed) + "\n").encode() + b"".join(rows[1:]))
                        cli("runs", "sync", retry_id, discard, expect_error="conflict")
                        assert cli("runs", "get", retry_id, user="observer")["status"] == "running"
                    log.write_bytes(shortened)
                    assert cli("runs", "sync", retry_id, discard)["delivered"] == 1
                    points = cli("runs", "metrics", retry_id, user="observer")["data"]
                    assert [p["step"] for p in points] == [json.loads(row)["step"] for row in rows]
                    log.write_bytes(b"".join(rows))
                    assert not queue.exists()
                # Recovery selected steps 2..130 and lost the ACK for 2..129.
                # Neither losing the log nor restoring step 1 can change that
                # selection. Appending 1 late would truncate the run chart.
                retry_id = "run_" + secrets.token_hex(12)
                queue = parked.parent.parent / retry_id
                queue.mkdir()
                retry = dict(partial, position=0)
                retry["report"] = dict(partial["report"], status="failed", run_id=retry_id,
                                       dataset_sha256=expected, offset=0)
                # The first POST and a fresh CLI loading state.json must agree,
                # even for settings that need 17 decimal digits to round-trip.
                retry["report"]["config"] = dict(retry["report"]["config"],
                                                 lr=1.1302960285125326e-7, warmup=1 / 11)
                # Exercise full precision through JSON, the receipt and PostgreSQL.
                recovered_rows = [
                    (json.dumps(dict(json.loads(rows[0]), step=i, loss=1 / (i + 1),
                                     tokens_per_sec=i * 8.112321131, lr=i * 1.7134897e-08)) + "\n").encode()
                    for i in range(1, 131)
                ]
                retry["recovery"] = {"reconciling": list(map(metric, recovered_rows[1:]))}
                report_steps(dict(retry["report"], status="running"), *recovered_rows[1:129])
                (queue / "state.json").write_text(json.dumps(retry))
                (queue / "metrics-notice").touch()
                restored_log.write_bytes(b"".join(recovered_rows))
                cli("runs", "list", expect_warning="finish interrupted metric recovery")
                assert cli("runs", "get", retry_id, user="observer")["status"] == "running"
                restored_log.unlink()
                assert cli("runs", "sync", retry_id)["delivered"] == 1
                points = cli("runs", "metrics", retry_id, user="observer")["data"]
                assert [p["step"] for p in points] == list(range(2, 131))
                chart = urllib.request.Request(f"{url}/v1/runs/{retry_id}/metrics?max_points=150",
                                               headers={"Authorization": f"Bearer {key}"})
                with urllib.request.urlopen(chart, timeout=5) as response:
                    assert [p["step"] for p in json.load(response)["data"]] == list(range(2, 131))
                assert not queue.exists()
                # A second machine can advance the same import to the same
                # cursor with a different selection. Even matching the last
                # point is insufficient when earlier observations differ.
                for same_end in (False, True):
                    other_id = "run_" + secrets.token_hex(12)
                    queue = parked.parent.parent / other_id
                    queue.mkdir()
                    report = dict(retry["report"], run_id=other_id, status="completed")
                    other_receipt = dict(retry, report=report)
                    state = queue / "state.json"
                    state.write_text(json.dumps(other_receipt))
                    other_rows = recovered_rows[:128]
                    if same_end:
                        other_rows[-1] = recovered_rows[128]
                    report_steps(dict(report, status="running"), *other_rows)
                    cli("runs", "sync", other_id, expect_error="Workspace metrics conflict")
                    assert json.loads(state.read_text()) == other_receipt
                    assert cli("runs", "get", other_id, user="observer")["status"] == "running"
                    points = cli("runs", "metrics", other_id, user="observer")["data"]
                    assert [p["step"] for p in points] == [json.loads(row)["step"] for row in other_rows]
                    queue.rename(home / other_id)
                # A terminal ACK can be lost with model/checkpoint transfers
                # pending. Only the matching final cursor permits the upload.
                terminal_id = "run_" + secrets.token_hex(12)
                queue = parked.parent.parent / terminal_id
                queue.mkdir()
                terminal_report = dict(retry["report"], run_id=terminal_id)
                report_steps(terminal_report, *rows)
                (queue / archive.name).hardlink_to(archive)
                state = queue / "state.json"
                terminal = dict(retry, report=terminal_report,
                                recovery={"reconciling": list(map(metric, rows[1:]))})
                state.write_text(json.dumps(terminal))
                cli("runs", "sync", terminal_id, expect_error="workspace metric count changed")
                assert not cli("runs", "checkpoints", terminal_id, user="observer")["data"]
                # Expire the events. The workspace still has the last point
                # and the immutable terminal cursor. Reject a different tail.
                expired = subprocess.run(
                    ["psql", "-X", "-d", env["DATABASE_URL"], "-v", "ON_ERROR_STOP=1", "-v", f"run={terminal_id}"],
                    input="DELETE FROM grad_job_events WHERE job_id=:'run' AND type='metric';", text=True)
                assert expired.returncode == 0
                assert not cli("runs", "metrics", terminal_id, user="observer")["data"]
                # The remaining point matches the shorter selection too.
                # Only the terminal ACK can detect the missing first row.
                cli("runs", "sync", terminal_id, expect_error="Workspace metrics conflict")
                assert not cli("runs", "checkpoints", terminal_id, user="observer")["data"]
                terminal["recovery"]["reconciling"] = list(map(metric, rows))
                terminal["recovery"]["reconciling"][-1]["loss"] = 42.0
                state.write_text(json.dumps(terminal))
                cli("runs", "sync", terminal_id, expect_error="Workspace metrics conflict")
                terminal["recovery"]["reconciling"] = list(map(metric, rows))
                state.write_text(json.dumps(terminal))
                assert cli("runs", "sync", terminal_id)["delivered"] == 1
                assert cli("runs", "checkpoints", terminal_id, user="observer")["data"]
                assert not queue.exists()
                # A lost ACK leaves the receipt up to a batch behind. Losing a
                # committed row locally must not shift step 3 into its slot.
                for case in ("short", "full", "retry", "closed"):
                    closed = case == "closed"
                    retry_id = "run_" + secrets.token_hex(12)
                    queue = parked.parent.parent / retry_id
                    queue.mkdir()
                    retry = dict(partial, position=0, final_bytes=len(rows[0]) if closed else None)
                    retry["report"] = dict(partial["report"], status="failed", run_id=retry_id,
                                           dataset_sha256=expected, offset=0)
                    (queue / "state.json").write_text(json.dumps(retry))
                    (queue / archive.name).hardlink_to(archive)
                    if closed:
                        # The workspace already closed at the shorter log. An
                        # ordinary sync must still transfer the pending backup.
                        report_steps(retry["report"], rows[0])
                        conflicting = dict(retry, report=dict(retry["report"], status="cancelled"))
                        (queue / "state.json").write_text(json.dumps(conflicting))
                        cli("runs", "sync", retry_id, expect_error="local receipt says cancelled")
                        (queue / "state.json").write_text(json.dumps(retry))
                        restored_log.write_bytes(b"".join(rows))
                        result = cli("runs", "sync", retry_id)
                        assert result["delivered"] == 1 and not result["runs"][0]["discarded_unsynced_metrics"]
                        wanted = rows[:1]
                    else:
                        wanted = rows.copy()
                        if case == "full":
                            # Filtering the overlap must not make a full batch
                            # look like EOF. Leave one more row for batch two.
                            wanted.extend((json.dumps(dict(json.loads(rows[-1]), step=i)) + "\n").encode()
                                          for i in range(len(rows) + 1, 131))
                        count, gap = (128, 5) if case == "full" else (2, 1)
                        if case == "retry":
                            # A repeated step may differ only in throughput.
                            point = dict(json.loads(rows[1]), tokens_per_sec=12.5)
                            wanted.insert(2, (json.dumps(point) + "\n").encode())
                        report_steps(dict(retry["report"], status="running"), *wanted[:count])
                        restored_log.write_bytes(b"".join(wanted[:gap] + [b"bad\n"] + wanted[gap + 1:]))
                        assert cli("runs", "sync", retry_id, discard)["delivered"] == 1
                    points = cli("runs", "metrics", retry_id, user="observer")["data"]
                    assert [p["step"] for p in points] == [json.loads(row)["step"] for row in wanted]
                    assert cli("runs", "checkpoints", retry_id, user="observer")["data"]
                    assert not queue.exists()
                # Discard can rescue complete rows even below the saved checkpoint.
                # A mismatched directory must never change the saved boundary.
                for trusted in (False, True):
                    salvage_id = "run_" + secrets.token_hex(12)
                    queue = parked.parent.parent / salvage_id
                    queue.mkdir()
                    salvage = dict(partial, position=0, final_bytes=sum(map(len, rows)))
                    salvage["report"] = dict(partial["report"], status="failed", run_id=salvage_id,
                                             dataset_sha256="" if trusted else expected, offset=0)
                    state_file = queue / "state.json"
                    state_file.write_text(json.dumps(salvage))
                    restored_log.write_bytes(rows[0] + b"\xff" + rows[1][1:] + rows[2][:3])
                    flags = [discard]
                    if trusted:
                        flags.extend(["--dataset-sha256", expected])
                    else:
                        (queue / newest.name).hardlink_to(newest)
                    snapshots.write_text("0" * 64)
                    cli("runs", "sync", salvage_id, *flags, expect_error="does not match" if trusted else "run_unavailable")
                    assert json.loads(state_file.read_text()) == salvage
                    snapshots.write_text(expected)
                    assert cli("runs", "sync", salvage_id, *flags)["delivered"] == 1
                    assert cli("runs", "get", salvage_id, user="observer")["current_step"] == 1
                    if not trusted:
                        assert cli("runs", "checkpoints", salvage_id)["data"]
                    assert not queue.exists()
                # A checkpoint-only grant never writes an adapter receipt.
                # A finished run still backs up its checkpoint and metrics.
                finished_id = "run_" + secrets.token_hex(12)
                queue = parked.parent.parent / finished_id
                queue.mkdir()
                (queue / archive.name).hardlink_to(archive)
                finished = json.loads(parked.read_text())
                finished["owner"].update(models=False, checkpoints=True)
                finished["report"]["run_id"] = finished_id
                (queue / "unstarted.json").write_text(json.dumps(finished))
                # A crash before rename can leave even a complete-looking
                # staging file. Only the checkpoint is trusted for recovery.
                (queue / "records.sha256.tmp").write_text("0" * 64)
                assert cli("runs", "sync")["delivered"] == 1
                state = cli("runs", "get", finished_id, user="observer")
                assert state["status"] == "completed" and not state.get("artifact_id")
                assert cli("runs", "checkpoints", finished_id)["data"]
                assert not queue.exists()
                # Without an initial ACK, a metrics-only run must not adopt a
                # restored directory's unverified dataset, even on explicit sync.
                unbound_id = "run_" + secrets.token_hex(12)
                queue = parked.parent.parent / unbound_id
                queue.mkdir()
                unbound = json.loads(parked.read_text())
                unbound["owner"].update(models=False, checkpoints=False)
                unbound["report"].update(run_id=unbound_id, dataset_sha256="", status="running", offset=0)
                unbound["position"] = 0
                state_file = queue / "state.json"
                state_file.write_text(json.dumps(unbound))
                fingerprint.write_text("0" * 64)
                cli("runs", "list")
                cli("runs", "sync", unbound_id, expect_error="--dataset-sha256")
                cli("runs", "sync", unbound_id, "--dataset-sha256", expected, expect_error="does not match")
                assert json.loads(state_file.read_text()) == unbound
                cli("runs", "get", unbound_id, user="observer", expect_error="not_found")
                # New trainers write an independent fingerprint before step 1.
                (queue / "records.sha256").write_text(expected)
                cli("runs", "list", expect_warning="Workspace delivery pending")
                cli("runs", "sync", unbound_id, expect_error="run_unavailable")
                cli("runs", "get", unbound_id, user="observer", expect_error="not_found")
                fingerprint.write_text(expected)
                cli("runs", "list", expect_warning=f"grad runs sync {unbound_id} to verify the final step")
                assert cli("runs", "get", unbound_id, user="observer")["status"] == "running"
                assert cli("runs", "sync", unbound_id)["delivered"] == 1
                assert not queue.exists()
                # Replay a completed metrics-only receipt after the first row
                # was acknowledged. A restored prefix reaches the saved cursor.
                metrics = original / "metrics.jsonl"
                rows = metrics.read_bytes().splitlines(keepends=True)
                final_step = json.loads(rows[-1])["step"]
                metrics_id = "run_" + secrets.token_hex(12)
                report = finished["report"]
                report.update(run_id=metrics_id, status="running", dataset_sha256=expected, offset=0)
                report_steps(report, rows[0])
                report.update(status="completed", offset=1)
                finished["position"] = len(rows[0])
                queue = parked.parent.parent / metrics_id
                queue.mkdir()
                current = queue / "state.json"
                current.write_text(json.dumps(finished))
                # An older receipt has no final step. Replay intact rows without
                # consuming the partial row or reporting a premature completion.
                metrics.write_bytes(b"".join(rows[:2]) + rows[2][:5])
                cli("runs", "list", expect_warning=f"grad runs sync {metrics_id} to verify the final step")
                progress = cli("runs", "get", metrics_id, user="observer")
                assert progress["current_step"] == 2 and progress["status"] == "running"
                pending = json.loads(current.read_text())
                assert pending["report"]["status"] == "completed" and pending["report"]["offset"] == 2
                assert pending["position"] == sum(map(len, rows[:2]))
                metrics.write_bytes(b"".join(rows[:2]))
                cli("runs", "sync", metrics_id, expect_error="metrics.jsonl")
                assert json.loads(current.read_text())["final_step"] == final_step
                assert actual_step == final_step
                # With a recorded step, a metrics-only retry needs no model.
                held = adapter.rename(home / "held-model")
                cli("runs", "sync", metrics_id, expect_error="metrics.jsonl")
                assert cli("runs", "get", metrics_id, user="observer")["status"] == "running"
                metrics.write_bytes(b"".join(rows))
                assert cli("runs", "sync", metrics_id)["delivered"] == 1
                restored = cli("runs", "get", metrics_id, user="observer")
                assert restored["status"] == "completed" and restored["current_step"] == final_step
                held.rename(adapter)
            receipt.write_text("0" * 64)
            cli("runs", "sync", expect_error="run_unavailable")
            receipt.write_text(digest)
            (original / ".run.lock").unlink()
            # Simulate interruption just after promoting the parked journal.
            if offline:
                cli("runs", "list")
                assert parked.exists() and not journal.exists()
                # A supplied digest cannot replace the original checkpoint's.
                verify = ("runs", "sync", run_id, "--dataset-sha256")
                cli(*verify, "0" * 64, expect_error="does not match the saved run")
                # Simulate an older login without checkpoint backup.
                pending = parked.read_bytes()
                held = [path.rename(home / path.name) for path in parked.parent.glob("*.recovery")]
                assert held
                cli("runs", "list")
                assert cli("runs", "sync", expect_warning=f"sync {run_id} --dataset-sha256")["delivered"] == 0
                cli("runs", "sync", run_id, expect_error="--dataset-sha256")
                cli("runs", "sync", "--dataset-sha256", expected, expect_error="RUN_ID")
                cli("runs", "sync", "../other", expect_error="full local run ID")
                cli(*verify, "bad", expect_error="64-digit")
                cli(*verify, "0" * 64, expect_error="does not match the saved run")
                assert parked.read_bytes() == pending and not journal.exists()
                # A current receipt can also predate the first metric report.
                # A valid-looking but unrelated digest must not be adopted.
                parked.rename(journal)
                # With no checkpoint, an empty receipt still requires an
                # independent digest and must not prevent a verified retry.
                evidence.write_bytes(b"")
                fingerprint.write_text("0" * 64)
                cli("runs", "list", expect_warning="Workspace delivery pending")
                cli("runs", "sync", run_id, expect_error="--dataset-sha256")
                cli(*verify, expected, expect_error="does not match the saved run")
                assert journal.read_bytes() == pending
                fingerprint.write_text(expected)
                journal.rename(parked)
                # A partial restore can return the adapter and records before
                # the step log. Never close the workspace run without its metrics.
                metrics = original / "metrics.jsonl"
                missing = metrics.rename(home / "pending-metrics")
                # A corrupt gzip stream may still match the archive filename.
                # A trusted digest gets past decoding but cannot bypass log checks.
                corrupt = b"invalid gzip"
                broken = parked.parent / f"1-{hashlib.sha256(corrupt).hexdigest()}.recovery"
                broken.write_bytes(corrupt)
                cli("runs", "sync", run_id, expect_error="no readable dataset digest")
                cli(*verify, expected, expect_error="metrics.jsonl")
                assert broken.read_bytes() == corrupt
                assert journal.exists() and receipt.read_text() == digest
                cli("runs", "sync", run_id, expect_error="metrics.jsonl")
                assert journal.exists()
                # Even a newline-aligned prefix looks complete to a JSONL reader.
                rows = missing.read_bytes().splitlines(keepends=True)
                assert len(rows) > 1
                metrics.write_bytes(rows[0])
                cli("runs", "sync", run_id, expect_error="metrics.jsonl")
                assert journal.exists() and receipt.read_text() == digest
                missing.rename(metrics)
                # Targeted sync must not process unrelated damaged receipts.
                (stalled / "state.json").write_text("{")
                cli(*verify, expected.upper(), expect_error="Checkpoint changed before backup")
                assert not cli("runs", "checkpoints", run_id, user="observer")["data"]
                assert broken.read_bytes() == corrupt
                broken.unlink()
                assert cli(*verify, expected.upper())["delivered"] == 1
                assert not parked.exists() and not journal.exists()
                (stalled / "state.json").write_text(json.dumps(stale))
                # Replay a crash after promotion, including the original
                # checkpoint uploads, against the same workspace run.
                parked.parent.mkdir(exist_ok=True)
                parked.write_bytes(pending)
                receipt.write_text(digest)
                for path in held:
                    path.rename(parked.parent / path.name)
                saved["report"]["dataset_sha256"] = (original / "records.sha256").read_text()
                journal.write_text(json.dumps(saved))
                # With a saved dataset digest but no saved completion, the
                # current receipt must independently check the final step.
                metrics.write_bytes(rows[0])
                cli("runs", "sync", run_id, expect_error="metrics.jsonl")
                assert json.loads(journal.read_text())["final_step"] == json.loads(rows[-1])["step"]
                metrics.write_bytes(b"".join(rows))
            assert cli("runs", "sync")["delivered"] == 1
            assert not parked.exists()
            assert cli("runs", "sync")["delivered"] == 0
        assert training.returncode == (130 if args.cancel else 0)
        state = cli("runs", "get", run_id, user="observer")
        assert "Private flower" not in json.dumps(state)
        assert state["cost_usd"] == 0
        if args.cancel:
            assert state["status"] == "cancelled"
            return
        assert state["status"] == "completed" and state["current_step"] == plan["estimated_steps"]
        if args.drop and offline:
            points = cli("runs", "metrics", run_id, user="observer")["data"]
            assert [point["step"] for point in points] == [json.loads(row)["step"] for row in rows]
        recovery = cli("runs", "checkpoints", run_id, user="observer")["data"]
        assert recovery and max(row["step"] for row in recovery) == state["current_step"], recovery
        chosen = min(recovery, key=lambda row: row["step"])
        restored = cli("checkpoints", "restore", chosen["id"], "--output", "resume", user="observer")
        assert restored["sha256"] == chosen["sha256"]
        prior = home / "observer/resume"
        assert (prior / "latest").read_text() == str(chosen["step"])
        assert b"Private flower" not in (prior / "plan.json").read_bytes()
        assert not list(prior.rglob("*.jsonl"))
        print("Verified", len(recovery), "checkpoints and second-machine recovery", flush=True)
        if args.drop:
            # A fresh signed-out profile must be able to continue using
            # only the restored state and the original local input.
            import shutil
            resume_home = home / "recovery"
            resume_home.mkdir()
            shutil.copyfile(device / "flowers.jsonl", resume_home / "flowers.jsonl")
            resumed = cli(*train, "--resume", str(prior), user="recovery")
            assert resumed["sha256"] and not resumed.get("sharing")
            runs = list((resume_home / ".grad/runs").glob("run_*"))
            assert len(runs) == 1
            first = (runs[0] / "metrics.jsonl").read_text().splitlines()[0]
            assert json.loads(first)["step"] == chosen["step"] + 1
            print("Verified resumed optimizer step", json.loads(first)["step"], flush=True)
        for _ in range(90):
            if state.get("artifact_id"):
                break
            time.sleep(1)
            state = cli("runs", "get", run_id, user="observer")
        version = state["artifact_id"]
        assert version and version.startswith("flowers@"), "Workspace model failed validation"
        artifact = cli("artifacts", "get", version, user="observer")
        assert artifact["run_id"] == run_id and artifact["format"] == "peft_lora"
        if args.tiny:
            print("Verified workspace adapter", version, artifact["size_bytes"], "bytes")
            return
        seed(home / "observer", args.cache)
        models = cli("models", "list", user="observer")
        saved = next(m for m in models if m["id"] == version)
        assert saved["sha256"] == artifact["sha256"] and not saved["cached_locally"]
        assert cli("models", "get", version, user="observer")["run_id"] == run_id
        response = cli("infer", version, "Private flower 6", "--local", "--temperature", "0",
                       "--quantization", "q4", "--max-tokens", "16", user="observer")
        assert response["text"].strip()
        assert next(m for m in cli("models", "list", user="observer") if m["id"] == version)["cached_locally"]
        assert cli("ps", user="observer")[0]["version"] == "flowers@" + artifact["sha256"]
        print("Verified", run_id, version, artifact["size_bytes"], "bytes")
    finally:
        if training and training.poll() is None:
            training.terminate()
            training.wait(timeout=60)
        try:
            cli("stop", "--all", user="observer")
        finally:
            stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=ROOT / "target/debug")
    parser.add_argument("--cache", type=Path, default=ROOT / "target/inference-assets")
    parser.add_argument("--tiny", action="store_true", help="Train the CPU test model and skip GGUF inference")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--drop", action="store_true")
    mode.add_argument("--cancel", action="store_true")
    mode.add_argument("--historical", action="store_true")
    mode.add_argument("--registered", action="store_true")
    options = parser.parse_args()
    options.bin = options.bin.resolve()
    with tempfile.TemporaryDirectory() as work:
        exercise(Path(work), options)
