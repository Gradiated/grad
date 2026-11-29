#!/usr/bin/env python3
"""Load and latency measurements for trainers (docs/TRAINER_API.md) on the real stack.

    GRAD_TRAINER_PYTHON=/path/to/torch/python scripts/load/trainers.py [--ops 200] [--idle 500] [--json out.json]

It starts its own ``gradp6-load-pg-<pid>`` Postgres (so it can read table sizes) and, in turn:

1. ``tests/harness/stack.ts --worker torch``: a warm trainer on ``test/tiny-qwen3`` (CPU). It times
   ``--ops`` serial no-op ``optim_step`` ops (the control path: enqueue, the worker's long-poll wake,
   result, the client's long-poll wake) and the same number pipelined, and reports p50/p99 of
   queue latency (``started_at - created_at``), run time, client wake (receipt - ``finished_at``)
   and end to end.
2. ``--worker none`` (no GPU worker, so nothing tries to load an 8B base): an RL-sized
   ``forward_backward`` (32 x 8,192 tokens with weights) on a ``qwen/qwen3-8b`` trainer: body
   bytes, POST latency, the op row's bytes in Postgres and the request object in S3; a fake worker
   takes it and posts a ``forward``-sized result (32 x 8,192 float32 log-probs). Then the request
   size limit (a 17 MiB body), and ``--idle`` trainers each claimed, given a saved state and parked
   by a fake worker: their rows and bytes, leases held, usage rows, and the claim and list latency
   with them all parked.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "sdks" / "python" / "tests"))
from _stack import Stack  # noqa: E402


def http(url: str, method: str = "GET", body: Any = None, token: str | None = None, raw: bytes | None = None) -> tuple[int, Any, float]:
    data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
    headers = {"Content-Type": "application/json"} if data is not None else {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            out = resp.read()
            status = resp.status
    except urllib.error.HTTPError as exc:
        out, status = exc.read(), exc.code
    took = time.perf_counter() - started
    try:
        return status, json.loads(out or b"{}"), took
    except json.JSONDecodeError:
        return status, out, took


def tensor(values: Any, fmt: str) -> dict[str, str]:
    import array

    a = array.array(fmt, values)
    return {"dtype": "int32" if fmt == "i" else "float32", "b64": base64.b64encode(a.tobytes()).decode()}


def ts(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def pct(values: list[float]) -> dict[str, float]:
    s = sorted(values)
    return {
        "n": len(s),
        "p50_ms": round(1000 * statistics.median(s), 1),
        "p99_ms": round(1000 * s[min(len(s) - 1, int(0.99 * len(s)))], 1),
        "max_ms": round(1000 * s[-1], 1),
    }


def psql(container: str, sql: str) -> str:
    return subprocess.run(
        ["docker", "exec", container, "psql", "-U", "postgres", "-d", "grad", "-At", "-c", sql],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def start_postgres() -> tuple[str, str]:
    name = f"gradp6-load-pg-{os.getpid()}"
    subprocess.run(
        ["docker", "run", "-d", "--rm", "--name", name, "-e", "POSTGRES_PASSWORD=postgres", "-e", "POSTGRES_DB=grad",
         "-p", "127.0.0.1::5432", "postgres:17-alpine"],
        check=True, capture_output=True,
    )
    port = subprocess.run(["docker", "port", name, "5432"], check=True, capture_output=True, text=True).stdout.split(":")[-1].strip()
    for _ in range(60):
        if subprocess.run(["docker", "exec", name, "pg_isready", "-U", "postgres"], capture_output=True).returncode == 0:
            break
        time.sleep(1)
    time.sleep(1)
    return name, f"postgres://postgres:postgres@127.0.0.1:{port}/grad"


def warm_latency(stack: Stack, n: int) -> dict[str, Any]:
    base, key = stack.base_url, stack.api_key
    _, t, _ = http(f"{base}/v1/trainers", "POST", {"model": "test/tiny-qwen3", "max_cost_usd": 1, "adapter": {"rank": 4, "alpha": 8}}, key)
    tid = t["id"]
    seq = 0

    def op(body: dict[str, Any]) -> dict[str, Any]:
        nonlocal seq
        seq += 1
        status, out, _ = http(f"{base}/v1/trainers/{tid}/optim_step", "POST", {"seq": seq, **body}, key)
        assert status == 202, out
        return out

    def wait(o: dict[str, Any]) -> tuple[dict[str, Any], float]:
        while True:
            _, out, _ = http(f"{base}/v1/trainers/{tid}/ops/{o['id']}?wait=30", token=key)
            if out["status"] in ("done", "failed"):
                return out, time.time()

    # Warm up: the worker loads the model and goes ready.
    wait(op({"lr": 1e-4}))
    serial: dict[str, list[float]] = {"queue": [], "run": [], "wake": [], "e2e": []}
    for _ in range(n):
        started = time.time()
        done, got = wait(op({"lr": 1e-4}))
        serial["queue"].append(ts(done["started_at"]) - ts(done["created_at"]))
        serial["run"].append(ts(done["finished_at"]) - ts(done["started_at"]))
        serial["wake"].append(max(0.0, got - ts(done["finished_at"])))
        serial["e2e"].append(got - started)
    # Pipelined: n ops posted back to back, then one long-poll for all of them.
    first = seq + 1
    started = time.time()
    posted = [op({"lr": 1e-4}) for _ in range(n)]
    post_s = time.time() - started
    after, finished = first - 1, []
    while len(finished) < n:
        _, page, _ = http(f"{base}/v1/trainers/{tid}/ops?after_seq={after}&wait=30&limit=200", token=key)
        finished += page["data"]
        if page["data"]:
            after = page["data"][-1]["seq"]
    total = time.time() - started
    queue = [ts(o["started_at"]) - ts(o["created_at"]) for o in finished]
    gaps = [ts(b["started_at"]) - ts(a["finished_at"]) for a, b in zip(finished, finished[1:])]
    http(f"{base}/v1/trainers/{tid}/close", "POST", {"abort": True}, key)
    assert len(posted) == n
    return {
        "serial": {k: pct(v) for k, v in serial.items()},
        "pipelined": {
            "ops": n,
            "post_s": round(post_s, 3),
            "total_s": round(total, 3),
            "ops_per_s": round(n / total, 1),
            "queue": pct(queue),
            "gap_between_ops": pct(gaps),
        },
    }


def rl_payloads(stack: Stack, pg: str) -> dict[str, Any]:
    base, key, wkey = stack.base_url, stack.api_key, stack.info["trainer_key"]
    _, t, _ = http(f"{base}/v1/trainers", "POST", {"model": "qwen/qwen3-8b", "max_cost_usd": 100}, key)
    tid = t["id"]
    rng = random.Random(1)
    data = [
        {
            "tokens": tensor([rng.randrange(150_000) for _ in range(8192)], "i"),
            "weights": tensor([0.0] + [1.0] * 8191, "f"),
        }
        for _ in range(32)
    ]
    body = json.dumps({"seq": 1, "data": data, "loss": {"type": "cross_entropy"}}).encode()
    posts = []
    status, op, took = http(f"{base}/v1/trainers/{tid}/forward_backward", "POST", raw=body, token=key)
    assert status == 202, op
    posts.append(took)
    for _ in range(4):  # resends: idempotent, the same op
        status, again, took = http(f"{base}/v1/trainers/{tid}/forward_backward", "POST", raw=body, token=key)
        assert status == 200 and again["id"] == op["id"], again
        posts.append(took)
    row = psql(pg, f"SELECT pg_column_size(o.*), coalesce(pg_column_size(o.request), 0), request_key FROM grad_trainer_ops o WHERE trainer_id = '{tid}'")
    row_bytes, request_bytes, request_key = row.split("|")

    # A fake worker takes it and posts a forward-sized result.
    worker = {"worker_id": "load-worker", "lease_seconds": 300, "kinds": ["trainer"]}
    _, claim, _ = http(f"{base}/v1/trainer-jobs/claim", "POST", worker, wkey)
    job = claim["job"]
    ref = {"worker_id": "load-worker", "attempt": job["attempt"]}
    http(f"{base}/v1/trainer-jobs/{tid}/ready", "POST", {**ref, "tokenizer_repo": "Qwen/Qwen3-8B", "tokenizer_revision": None, "template_revision": "qwen3@3", "stop_token_ids": [151645]}, wkey)
    _, nxt, take_s = http(f"{base}/v1/trainer-jobs/{tid}/ops/next", "POST", {**ref, "after_seq": 0, "wait_s": 0}, wkey)
    fetched = urllib.request.urlopen(nxt["op"]["request_url"], timeout=60).read()
    result = {
        "logprobs": [tensor([-1.5] * 8192, "f") for _ in range(32)],
        "loss": None, "loss_sum": None, "weight_sum": None, "metrics": None,
    }
    result_body = json.dumps({**ref, "status": "done", "tokens": 32 * 8192, "step": 0, "result": result}).encode()
    _, accepted, result_s = http(f"{base}/v1/trainer-jobs/{tid}/ops/1/result", "POST", raw=result_body, token=wkey)
    assert accepted.get("accepted"), accepted
    after = psql(pg, f"SELECT pg_column_size(o.*), result_key IS NOT NULL, request_key IS NULL FROM grad_trainer_ops o WHERE trainer_id = '{tid}'")
    _, final, get_s = http(f"{base}/v1/trainers/{tid}/ops/{op['id']}", token=key)
    out = urllib.request.urlopen(final["result_url"], timeout=60).read()
    usage = psql(pg, f"SELECT count(*), sum(tokens) FROM grad_usage WHERE ref_id = '{tid}'")

    # The size limit: a 17 MiB body.
    big = json.dumps({"seq": 2, "data": [{"tokens": {"dtype": "int32", "b64": "A" * (17 * 1024 * 1024)}}], "loss": {"type": "cross_entropy"}}).encode()
    try:
        limit_status, limit_body, _ = http(f"{base}/v1/trainers/{tid}/forward_backward", "POST", raw=big, token=key)
    except urllib.error.URLError as exc:  # the server answers 413 and closes before the body is all sent
        limit_status, limit_body = 0, {"code": f"connection closed early ({exc.reason})"}
    _, after_limit, _ = http(f"{base}/v1/trainers/{tid}", token=key)
    return {
        "forward_backward_32x8192": {
            "body_bytes": len(body),
            "post_first_ms": round(1000 * posts[0], 1),
            "post_resend_ms": pct(posts[1:]),
            "op_row_bytes": int(row_bytes),
            "request_inline_bytes": int(request_bytes),
            "request_in_storage": bool(request_key),
            "request_object_bytes": len(fetched),
            "worker_take_ms": round(1000 * take_s, 1),
        },
        "forward_result_32x8192": {
            "result_body_bytes": len(result_body),
            "post_ms": round(1000 * result_s, 1),
            "op_row_bytes_after": int(after.split("|")[0]),
            "result_in_storage": after.split("|")[1] == "t",
            "request_object_deleted": after.split("|")[2] == "t",
            "get_op_ms": round(1000 * get_s, 1),
            "result_object_bytes": len(out),
        },
        "usage_rows": usage,
        "body_17mib": {
            "status": limit_status,
            "code": limit_body.get("code") if isinstance(limit_body, dict) else None,
            "trainer_next_seq_after": after_limit["next_seq"],
        },
    }


def idle_trainers(stack: Stack, pg: str, n: int) -> dict[str, Any]:
    base, key, wkey = stack.base_url, stack.api_key, stack.info["trainer_key"]
    before = psql(pg, "SELECT pg_total_relation_size('grad_trainers') + pg_total_relation_size('grad_trainer_ops') + pg_total_relation_size('grad_jobs') + pg_total_relation_size('grad_artifacts')")
    started = time.time()
    ids = []
    for i in range(n):
        _, t, _ = http(f"{base}/v1/trainers", "POST", {"model": "qwen/qwen3-8b", "max_cost_usd": 10, "name": f"idle-{i}"}, key)
        ids.append(t["id"])
    create_s = time.time() - started
    park_s = []
    state = b"fake-state-bundle"
    sha = hashlib.sha256(state).hexdigest()
    for i, tid in enumerate(ids):
        worker = {"worker_id": f"idle-w{i}", "lease_seconds": 300, "kinds": ["trainer"]}
        t0 = time.time()
        _, claim, _ = http(f"{base}/v1/trainer-jobs/claim", "POST", worker, wkey)
        job = claim["job"]
        assert job and job["id"] == tid, claim
        ref = {"worker_id": f"idle-w{i}", "attempt": job["attempt"]}
        http(f"{base}/v1/trainer-jobs/{tid}/ready", "POST", {**ref, "tokenizer_repo": None, "tokenizer_revision": None, "template_revision": "qwen3@3", "stop_token_ids": []}, wkey)
        _, ticket, _ = http(f"{base}/v1/trainer-jobs/{tid}/uploads", "POST", {**ref, "kind": "checkpoint", "sha256": sha, "size_bytes": len(state)}, wkey)
        put = urllib.request.Request(ticket["url"], data=state, headers=ticket["headers"], method="PUT")
        urllib.request.urlopen(put, timeout=60).read()
        _, ckpt, _ = http(f"{base}/v1/trainer-jobs/{tid}/states", "POST", {**ref, "seq": 0, "step": 0, "upload_id": ticket["upload_id"], "reason": "park"}, wkey)
        _, parked, _ = http(f"{base}/v1/trainer-jobs/{tid}/park", "POST", {**ref, "checkpoint_id": ckpt["checkpoint_id"]}, wkey)
        assert parked.get("parked"), parked
        park_s.append(time.time() - t0)
    after = psql(pg, "SELECT pg_total_relation_size('grad_trainers') + pg_total_relation_size('grad_trainer_ops') + pg_total_relation_size('grad_jobs') + pg_total_relation_size('grad_artifacts')")
    leases = psql(pg, "SELECT count(*) FROM grad_jobs WHERE kind = 'trainer' AND worker_id IS NOT NULL")
    parked_n = psql(pg, "SELECT count(*) FROM grad_jobs WHERE kind = 'trainer' AND status = 'parked'")
    usage = psql(pg, "SELECT count(*) FROM grad_usage WHERE kind = 'trainer' AND ref_id LIKE 'trn_%' AND ref_id IN (SELECT id FROM grad_trainers WHERE name LIKE 'idle-%')")
    claims = [http(f"{base}/v1/trainer-jobs/claim", "POST", {"worker_id": "probe", "lease_seconds": 60, "kinds": ["trainer", "train"]}, wkey)[2] for _ in range(50)]
    lists = [http(f"{base}/v1/trainers?limit=50", token=key)[2] for _ in range(50)]
    plan = psql(pg, "EXPLAIN (ANALYZE, BUFFERS OFF, TIMING OFF, SUMMARY ON) SELECT * FROM grad_jobs WHERE kind = 'trainer' AND status = 'queued'").splitlines()[-1]
    # Every one resumes on its next op: queued again, the parked state named for the claim.
    _, op, wake_s = http(f"{base}/v1/trainers/{ids[0]}/optim_step", "POST", {"seq": 1, "lr": 1e-4}, key)
    _, t, _ = http(f"{base}/v1/trainers/{ids[0]}", token=key)
    return {
        "trainers": n,
        "create_s": round(create_s, 2),
        "claim_ready_save_park": pct(park_s),
        "bytes_per_parked_trainer": (int(after) - int(before)) // n,
        "leases_held": int(leases),
        "parked": int(parked_n),
        "usage_rows": int(usage),
        "empty_claim_with_all_parked": pct(claims),
        "list_50": pct(lists),
        "queued_scan": plan,
        "resume_on_op": {"post_ms": round(1000 * wake_s, 1), "status_after": t["status"]},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ops", type=int, default=200)
    parser.add_argument("--idle", type=int, default=500)
    parser.add_argument("--json")
    args = parser.parse_args()
    os.environ.setdefault("TMPDIR", "/root/grad-work/tmp")
    report: dict[str, Any] = {}
    pg, url = start_postgres()
    try:
        stack = Stack(worker="torch", database_url=url)
        try:
            report["warm_ops"] = warm_latency(stack, args.ops)
            print(json.dumps(report["warm_ops"]), flush=True)
        finally:
            stack.close()
        stack = Stack(worker="none", database_url=url)
        try:
            report["rl_payloads"] = rl_payloads(stack, pg)
            print(json.dumps(report["rl_payloads"]), flush=True)
            report["idle"] = idle_trainers(stack, pg, args.idle)
        finally:
            stack.close()
    finally:
        subprocess.run(["docker", "rm", "-f", pg], capture_output=True)
    text = json.dumps(report, indent=2)
    print(text)
    if args.json:
        Path(args.json).write_text(text)


if __name__ == "__main__":
    main()
