#!/usr/bin/env python3
"""Dataset scale harness: imports, syncs, folds, filters, pages, samples and a training read
on a live grad stack, with wall time, rows/s, MB/s, bytes read and peak RSS for each.

    # Boot a stack here (Postgres + SeaweedFS in Docker, grad-server, 4 import workers):
    GRAD_TRAINER_PYTHON=/path/to/venv/bin/python \\
      scripts/load/datasets/harness.py --rows 2000000 --workers 4 --out results/

    # Against a real bucket (credentials from the AWS default chain):
    ... --s3-bucket my-bucket --s3-region us-east-1 --workspace ws_dsscale_run1

Steps (``--steps`` picks a subset, in this order):

``import``       Generate ``--rows`` trace-shaped records (tracegen.py, ``--profile``) as
                 gzip JSONL shards of ``--shard-rows``, upload each and import it into
                 dataset ``big`` (``--parallel-imports`` at a time), then wait for the version
                 to become readable (its first fold). Shards are generated in batches before
                 their imports start, so generation never competes with the import for CPU.
``fold-small``   Push a 100k-record dataset and time its fold.
``syncs``        ``--syncs`` minute syncs at ``--events-per-hour`` into ``big``: each pushes
                 that minute's new events (timestamped now) plus late scores for 1% of the
                 previous minute's, as a staged push. Per sync: push latency and the lag
                 until the version is readable (throttled folds of a big dataset).
``late-scores``  Two rounds of late scores for ``--late-fraction`` of ``big``'s ids, as
                 imports. Round 1 is meant to fold as a minor fold (into the delta), round 2
                 to cross ``GRAD_DATASET_MAJOR_FOLD_RATIO`` (``--major-ratio``, passed to the
                 stack) and fold into the base: the fold kind is read from the catalog.
``filters``      Selective (one day, a high score threshold) and broad (env=prod, a low
                 threshold) filters: time to a readable view, its size, bytes read.
``pages``        API record pages (first page, following the cursor, 1000-record pages, a
                 pinned older version) and the run planner's sample (``POST /v1/runs/plan``).
``train-read``   Create a run (pinning the version), claim its job as a worker and load the
                 dataset with the worker's own ``_load_dataset``, then iterate every record.
``export``       Dataset exports (``--export-formats``): time to files, rows/s, MB/s, bytes per row.
``compression``  The same records as raw JSONL, gzip JSONL and grad.dataset/2 Parquet
                 (id_hash-sorted ingest segments and time-sorted fold-style files), bytes per
                 row by column (typed columns versus payload), and the bytes the stack stored.

Dataset jobs (folds, filters, exports) are timed one by one from the catalog (``grad_jobs``
kind ``dataset``): run and queue time, S3 bytes sent and worker rchar while each ran, peak
worker RSS, and the fold it produced (kind, bucket bits, rows; ``split`` marks the 1 → 64
bucket split). ``syncs`` and ``late-scores`` also probe API page latency while the head has a
delta (``delta_rows`` from the catalog).

Bytes read: the S3 server's transmitted bytes (SeaweedFS: its container's network counters;
AWS: the host's received bytes), and ``rchar`` of the API and worker processes. Peak RSS is
sampled every 0.5 s per role (process trees: API, workers, S3, Postgres).

Every number is **measured** on the stack it ran on; results.json keeps the raw values and
results.md a summary. The harness deletes its datasets at the end (``--keep`` keeps them).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import hashlib
import json
import os
import platform
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tracegen  # noqa: E402

REPO = Path(os.environ.get("GRAD_REPO") or HERE.parents[2])
# Set by SIGTERM: threads polling a job (imports run in a pool) give up, so the run can stop.
STOP = threading.Event()  # the grad checkout under test
PAGE = os.sysconf("SC_PAGE_SIZE")
MB = 1024 * 1024


# --- Process sampling -----------------------------------------------------------------------

def _children() -> dict[int, list[int]]:
    kids: dict[int, list[int]] = {}
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            with open(f"/proc/{entry.name}/stat", "rb") as fh:
                stat = fh.read()
            ppid = int(stat[stat.rindex(b")") + 2:].split()[1])
        except (OSError, ValueError):
            continue
        kids.setdefault(ppid, []).append(int(entry.name))
    return kids


def _tree(roots: list[int], kids: dict[int, list[int]]) -> list[int]:
    out, stack = [], list(roots)
    while stack:
        pid = stack.pop()
        out.append(pid)
        stack.extend(kids.get(pid, ()))
    return out


def _read(path: str) -> str:
    try:
        with open(path) as fh:
            return fh.read()
    except OSError:
        return ""


def _net_bytes(pid: int | None) -> tuple[int, int]:
    """(rx, tx) over every non-loopback interface of ``pid``'s network namespace (None: host)."""
    text = _read(f"/proc/{pid}/net/dev" if pid else "/proc/net/dev")
    rx = tx = 0
    for line in text.splitlines()[2:]:
        name, _, rest = line.partition(":")
        if name.strip() == "lo":
            continue
        cols = rest.split()
        if len(cols) >= 9:
            rx += int(cols[0])
            tx += int(cols[8])
    return rx, tx


class Monitor(threading.Thread):
    """Samples RSS and IO of each role's process tree; windows give per-step peaks and deltas."""

    def __init__(self, roots: Callable[[], dict[str, list[int]]], interval: float = 0.5, s3_pid: int | None = None) -> None:
        super().__init__(daemon=True)
        self.roots_fn, self.interval, self.s3_pid = roots, interval, s3_pid
        self.roots = roots()
        self.lock = threading.Lock()
        self.sample_lock = threading.Lock()
        self.windows: dict[int, dict[str, Any]] = {}
        self.next_id = 0
        self.last_io: dict[int, tuple[str, int, int]] = {}
        self.retired: dict[str, list[int]] = {}
        self.peak_all: dict[str, float] = {}
        self.stop_event = threading.Event()
        self.sample()

    def sample(self) -> dict[str, Any]:
        with self.sample_lock:  # the job watcher samples from its own thread
            return self._sample()

    def _sample(self) -> dict[str, Any]:
        self.samples = getattr(self, "samples", 0) + 1
        if self.samples % 20 == 0:  # a restarted worker container has a new PID
            try:
                self.roots = self.roots_fn()
            except Exception:  # noqa: BLE001
                pass
        kids = _children()
        rss: dict[str, float] = {}
        io: dict[str, list[int]] = {role: list(v) for role, v in self.retired.items()}
        seen: set[int] = set()
        for role, roots in self.roots.items():
            total = 0
            for pid in _tree(roots, kids):
                statm = _read(f"/proc/{pid}/statm").split()
                if len(statm) > 1:
                    total += int(statm[1]) * PAGE
                fields = dict(line.split(": ", 1) for line in _read(f"/proc/{pid}/io").splitlines() if ": " in line)
                if fields:
                    rchar, wchar = int(fields.get("rchar", 0)), int(fields.get("wchar", 0))
                    self.last_io[pid] = (role, rchar, wchar)
                seen.add(pid)
            rss[role] = total / MB
        # Counters of exited processes (a worker's import subprocesses) stay counted.
        for pid in [p for p in self.last_io if p not in seen]:
            role, rchar, wchar = self.last_io.pop(pid)
            r = self.retired.setdefault(role, [0, 0])
            r[0] += rchar
            r[1] += wchar
        io = {role: list(v) for role, v in self.retired.items()}
        for pid, (role, rchar, wchar) in self.last_io.items():
            r = io.setdefault(role, [0, 0])
            r[0] += rchar
            r[1] += wchar
        snap = {"t": time.monotonic(), "rss": rss, "io": io, "s3_net": _net_bytes(self.s3_pid) if self.s3_pid else None,
                "host_net": _net_bytes(None)}
        with self.lock:
            for role, value in rss.items():
                self.peak_all[role] = max(self.peak_all.get(role, 0.0), value)
            for w in self.windows.values():
                for role, value in rss.items():
                    w["peak"][role] = max(w["peak"].get(role, 0.0), value)
            self.current = snap
        return snap

    def run(self) -> None:
        while not self.stop_event.wait(self.interval):
            try:
                self.sample()
            except Exception as exc:  # noqa: BLE001 - sampling must never stop a run
                print(f"monitor: {exc}", file=sys.stderr)

    def open(self) -> int:
        snap = self.sample()
        with self.lock:
            self.next_id += 1
            self.windows[self.next_id] = {"start": snap, "peak": dict(snap["rss"])}
            return self.next_id

    def close(self, wid: int) -> dict[str, Any]:
        end = self.sample()
        with self.lock:
            w = self.windows.pop(wid)
        start = w["start"]
        out: dict[str, Any] = {"peak_rss_mb": {k: round(v, 1) for k, v in w["peak"].items()}}
        out["rchar_mb"] = {role: round((end["io"].get(role, [0, 0])[0] - start["io"].get(role, [0, 0])[0]) / MB, 1)
                           for role in ("api", "worker")}
        if end["s3_net"] and start["s3_net"]:
            out["s3_sent_mb"] = round((end["s3_net"][1] - start["s3_net"][1]) / MB, 1)
            out["s3_received_mb"] = round((end["s3_net"][0] - start["s3_net"][0]) / MB, 1)
        out["host_rx_mb"] = round((end["host_net"][0] - start["host_net"][0]) / MB, 1)
        out["host_tx_mb"] = round((end["host_net"][1] - start["host_net"][1]) / MB, 1)
        return out


# --- API client -----------------------------------------------------------------------------

class ApiError(RuntimeError):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"HTTP {status}: {body[:400]}")
        self.status, self.body = status, body


class Api:
    def __init__(self, base_url: str, key: str) -> None:
        self.base, self.key = base_url.rstrip("/"), key

    def call(self, method: str, path: str, body: Any = None, *, key: str | None = None, timeout: float = 3600,
             retry_503: float = 600) -> tuple[int, Any]:
        data = json.dumps(body).encode() if body is not None else None
        deadline = time.monotonic() + retry_503
        while True:
            req = urllib.request.Request(self.base + path, data=data, method=method)
            req.add_header("Authorization", f"Bearer {key or self.key}")
            if data is not None:
                req.add_header("Content-Type", "application/json")
            try:
                with urllib.request.urlopen(req, timeout=timeout) as res:
                    raw = res.read()
                    return res.status, (json.loads(raw) if raw else None)
            except urllib.error.HTTPError as exc:
                text = exc.read().decode(errors="replace")
                if exc.code == 503 and time.monotonic() < deadline:
                    time.sleep(float(exc.headers.get("Retry-After") or 2))
                    continue
                raise ApiError(exc.code, text) from None

    def get(self, path: str, **kw: Any) -> Any:
        return self.call("GET", path, **kw)[1]

    def post(self, path: str, body: Any, **kw: Any) -> Any:
        return self.call("POST", path, body, **kw)[1]

    def upload(self, path: Path) -> str:
        """Stages a file (POST /v1/uploads, then PUT); returns its upload id."""
        digest = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(8 * MB), b""):
                digest.update(chunk)
        size = path.stat().st_size
        ticket = self.post("/v1/uploads", {"purpose": "dataset_import", "filename": path.name, "size_bytes": size,
                                           "sha256": digest.hexdigest()})
        for attempt in range(5):
            with open(path, "rb") as fh:
                req = urllib.request.Request(ticket["url"], data=fh, method="PUT")
                for k, v in ticket["headers"].items():
                    req.add_header(k, v)
                if not any(k.lower() == "content-length" for k in ticket["headers"]):
                    req.add_header("Content-Length", str(size))
                try:
                    with urllib.request.urlopen(req, timeout=3600) as res:
                        res.read()
                    return str(ticket["upload_id"])
                except (urllib.error.URLError, ConnectionError) as exc:
                    if attempt == 4:
                        raise
                    print(f"upload retry {attempt + 1}: {exc}", file=sys.stderr)
                    time.sleep(2 + attempt * 3)
        raise AssertionError("unreachable")

    def dataset(self, name: str) -> dict[str, Any]:
        return self.get(f"/v1/datasets/{name}")


# --- Helpers --------------------------------------------------------------------------------

def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    return round(values[min(len(values) - 1, int(round(q * (len(values) - 1))))], 4)


def _gen_chunk(args: tuple[Path, int, int, int, int, str, float, int]) -> dict[str, int]:
    path, seed, start, count, span, profile, updates, epoch = args
    rows = tracegen.records(seed, start, count, span, updates=updates, epoch=epoch, profile=profile)
    return tracegen.write_jsonl(path, rows, level=1)


def generate(pool: cf.ProcessPoolExecutor, path: Path, *, seed: int, start: int, count: int, span: int, profile: str,
             procs: int, updates: float = 0.0, epoch: int = 1) -> dict[str, int]:
    """A gzip JSONL file of rows [start, start + count), generated in parallel as gzip members."""
    pieces = max(1, min(procs * 2, count // 20_000))
    step = -(-count // pieces)
    jobs = []
    for k in range(pieces):
        s = start + k * step
        n = min(step, start + count - s)
        if n > 0:
            jobs.append((path.with_suffix(f".{k:04d}.gz"), seed, s, n, span, profile, updates, epoch))
    stats = list(pool.map(_gen_chunk, jobs))
    with open(path, "wb") as out:
        for job in jobs:
            with open(job[0], "rb") as fh:
                shutil.copyfileobj(fh, out, 16 * MB)
            job[0].unlink()
    return {"rows": sum(s["rows"] for s in stats), "raw_bytes": sum(s["raw_bytes"] for s in stats), "file_bytes": path.stat().st_size}


class JobWatcher(threading.Thread):
    """Times every dataset job (fold, filter, export) from the catalog: polls grad_jobs each
    second, opens a monitor window when a job is first seen running and closes it when the job
    finishes, so each job gets its run time, queue time, S3 bytes sent, worker rchar and peak
    RSS. Jobs that overlap share the bytes of their window (``overlapping`` says so)."""

    SQL = ("SELECT id, status, payload->>'op', coalesce(payload->>'mode', ''), payload->>'dataset_id', "
           "extract(epoch FROM created_at), attempt FROM grad_jobs WHERE kind = 'dataset' AND "
           "(status IN ('queued', 'running') OR updated_at > now() - interval '2 minutes')")

    def __init__(self, stack: Any, monitor: Monitor) -> None:
        super().__init__(daemon=True)
        self.stack, self.monitor = stack, monitor
        self.jobs: dict[str, dict[str, Any]] = {}
        self.stop_event = threading.Event()
        self.available = True

    def poll(self) -> None:
        rows = self.stack.psql(self.SQL)
        now = time.time()
        running = {r[0] for r in rows if r[1] == "running"}
        for jid, status, op, mode, dataset_id, created, attempt in rows:
            job = self.jobs.setdefault(jid, {"id": jid, "op": op, "mode": mode or None, "dataset_id": dataset_id,
                                             "created_at": float(created), "attempts": 0})
            job["attempts"] = int(attempt)
            if status == "running" and "window" not in job and "finished" not in job:
                job["window"] = self.monitor.open()
                job["started"] = now
                job["queue_s"] = round(now - job["created_at"], 2)
                job["overlapping"] = len(running) > 1
            elif status not in ("queued", "running") and "finished" not in job:
                job["finished"] = now
                job["status"] = status
                if "window" in job:
                    usage = self.monitor.close(job.pop("window"))
                    job["run_s"] = round(now - job["started"], 2)
                    job["s3_sent_mb"] = usage.get("s3_sent_mb")
                    job["worker_rchar_mb"] = usage["rchar_mb"].get("worker")
                    job["host_rx_mb"] = usage.get("host_rx_mb")
                    job["peak_worker_rss_mb"] = usage["peak_rss_mb"].get("worker")
                else:  # finished between two polls
                    job["run_s"] = None
                if len(running) > 0:
                    job["overlapping"] = True

    def run(self) -> None:
        ticks = 0
        while not self.stop_event.wait(1.0):
            ticks += 1
            if ticks % 30 == 1 and hasattr(self.stack, "worker_report") and self.stack.worker_containers:
                try:  # a snapshot survives a preemption that takes the containers down first
                    self.worker_snapshot = self.stack.worker_report()
                except Exception:  # noqa: BLE001
                    pass
            try:
                self.poll()
            except Exception as exc:  # noqa: BLE001 - no dataset jobs on this revision, or no database access
                self.available = False
                print(f"job watcher stopped: {str(exc)[:200]}", file=sys.stderr)
                return

    def report(self) -> list[dict[str, Any]]:
        """Finished jobs with the fold each produced (kind, bucket bits, rows, bytes, files)."""
        try:
            folds = {r[0]: r[1:] for r in self.stack.psql(
                "SELECT f.job_id, f.kind, f.version, f.bucket_bits, f.rows, f.records, f.bytes, "
                "(SELECT count(*) FROM grad_dataset_fold_files ff WHERE ff.fold_id = f.id), d.name "
                "FROM grad_dataset_folds f JOIN grad_datasets d ON d.id = f.dataset_id WHERE f.job_id IS NOT NULL "
                "UNION ALL SELECT j.id, s.kind, s.version, s.bucket_bits, s.rows, s.records, s.bytes, s.files, d.name "
                "FROM grad_jobs j JOIN grad_datasets d ON d.id = j.payload->>'dataset_id' "
                "CROSS JOIN LATERAL jsonb_to_record(j.payload->'fold_stats') "
                "AS s(kind text, version integer, bucket_bits integer, rows bigint, records bigint, bytes bigint, files bigint) "
                "WHERE j.kind='dataset' AND j.status='completed' AND j.payload->>'op'='fold' "
                "AND j.payload ? 'fold_stats' AND NOT (j.payload ? 'result')")}
        except Exception:  # noqa: BLE001
            folds = {}
        out = []
        prev_bits: dict[str, int] = {}
        for job in sorted(self.jobs.values(), key=lambda j: j["created_at"]):
            if "finished" not in job:
                continue
            rec = {k: v for k, v in job.items() if k not in ("window", "started", "finished")}
            f = folds.get(job["id"])
            if f:
                kind, version, bits, rows, records, size, files, name = f
                rec.update({"dataset": name, "fold_kind": kind, "version": int(version), "bucket_bits": int(bits),
                            "rows": int(rows), "records": int(records), "bytes": int(size), "files": int(files)})
                if kind == "base":
                    rec["split"] = int(bits) > prev_bits.get(name, 0)
                    prev_bits[name] = int(bits)
            out.append(rec)
        return out


class Run:
    def __init__(self, args: argparse.Namespace, api: Api, monitor: Monitor, stack: Any) -> None:
        self.args, self.api, self.monitor, self.stack = args, api, monitor, stack
        self.results: dict[str, Any] = {"steps": {}, "notes": []}
        self.tmp = Path(args.tmp)
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.pool = cf.ProcessPoolExecutor(args.gen_procs)
        self.created: list[str] = []
        self.big = args.dataset
        self.has_folds: bool | None = None

    # -- recording -------------------------------------------------------------------------
    def record(self, name: str, data: dict[str, Any]) -> None:
        self.results["steps"][name] = data
        print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {name}: {json.dumps(data)[:600]}", flush=True)
        self.save()

    def note(self, text: str) -> None:
        self.results["notes"].append(text)
        print(f"note: {text}", flush=True)

    def save(self) -> None:
        out = Path(self.args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(self.results, indent=2, default=str))

    def measure(self, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        wid = self.monitor.open()
        t0 = time.monotonic()
        try:
            data = fn()
        finally:
            usage = self.monitor.close(wid)
        data = {"wall_s": round(time.monotonic() - t0, 3), **data, **usage}
        return data

    # -- dataset state ---------------------------------------------------------------------
    def wait_ready(self, name: str, version: int, timeout: float) -> float | None:
        """Seconds until ``name``'s ready_version reaches ``version`` (None: no folds here)."""
        t0 = time.monotonic()
        while True:
            ds = self.api.dataset(name)
            if "ready_version" not in ds:
                self.has_folds = False
                return None
            self.has_folds = True
            if int(ds["ready_version"]) >= version:
                return round(time.monotonic() - t0, 3)
            if time.monotonic() - t0 > timeout:
                raise TimeoutError(f"{name} version {version} not ready after {timeout}s (ready {ds['ready_version']})")
            time.sleep(0.25)

    def folds(self, name: str) -> list[dict[str, Any]]:
        """The dataset's folds from the catalog (empty when the revision has none)."""
        try:
            rows = self.stack.psql(
                "SELECT f.kind, f.version, f.bucket_bits, f.rows, f.records, f.bytes, f.created_at, "
                "(SELECT count(*) FROM grad_dataset_fold_files ff WHERE ff.fold_id = f.id) "
                f"FROM grad_dataset_folds f JOIN grad_datasets d ON d.id = f.dataset_id WHERE d.name = '{name}' "
                "ORDER BY f.created_at")
        except Exception:  # noqa: BLE001 - no fold tables on this revision, or no psql (external stack)
            return []
        return [{"kind": r[0], "version": int(r[1]), "bucket_bits": int(r[2]), "rows": int(r[3]), "records": int(r[4]),
                 "bytes": int(r[5]), "created_at": r[6], "files": int(r[7])} for r in rows]

    def stored_bytes(self, name: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for label, sql in (
            ("parts", "SELECT count(*), coalesce(sum(p.size_bytes),0) FROM grad_dataset_parts p JOIN grad_datasets d ON d.id = p.dataset_id "
                      f"WHERE d.name = '{name}'"),
            ("parts", "SELECT count(*), coalesce(sum(p.bytes),0) FROM grad_dataset_parts p JOIN grad_datasets d ON d.id = p.dataset_id "
                      f"WHERE d.name = '{name}'"),
        ):
            if label in out:
                continue
            try:
                n, size = self.stack.psql(sql)[0]
                out[label] = {"count": int(n), "bytes": int(size)}
            except Exception:  # noqa: BLE001
                continue
        folds = self.folds(name)
        if folds:
            out["folds"] = folds
        return out

    # -- steps -----------------------------------------------------------------------------
    def import_file(self, name: str, path: Path, label: str) -> dict[str, Any]:
        t0 = time.monotonic()
        upload_id = self.api.upload(path)
        t_up = time.monotonic()
        job = self.api.post(f"/v1/datasets/{name}/imports", {"source": {"kind": "upload", "upload_id": upload_id, "format": "jsonl"},
                                                             "connector": "grad_trajectories"})
        while job["status"] not in ("completed", "failed"):
            if STOP.is_set():
                raise RuntimeError("stopped (SIGTERM)")
            time.sleep(0.5)
            job = self.api.get(f"/v1/imports/{job['id']}")
        if job["status"] == "failed":
            raise RuntimeError(f"import {label} failed: {job.get('error')}")
        done = time.monotonic()
        return {"label": label, "upload_s": round(t_up - t0, 3), "import_s": round(done - t_up, 3), "done_at": done,
                "imported": job.get("imported_count"), "dropped": job.get("dropped_count"), "version": job.get("dataset_version")}

    def step_import(self) -> None:
        a = self.args
        shards = [(k * a.shard_rows, min(a.shard_rows, a.rows - k * a.shard_rows)) for k in range(-(-a.rows // a.shard_rows))]
        batch = max(1, a.batch_shards)
        gen_s = import_s = 0.0
        raw = gz = 0
        per_import: list[dict[str, Any]] = []
        wid = self.monitor.open()
        t_all = time.monotonic()
        last_version = 0
        for b in range(0, len(shards), batch):
            files = []
            t0 = time.monotonic()
            for k, (start, count) in enumerate(shards[b:b + batch], start=b):
                path = self.tmp / f"shard-{k:05d}.jsonl.gz"
                st = generate(self.pool, path, seed=a.seed, start=start, count=count, span=a.rows, profile=a.profile, procs=a.gen_procs)
                raw += st["raw_bytes"]
                gz += st["file_bytes"]
                files.append((k, path, st))
            gen_s += time.monotonic() - t0
            t0 = time.monotonic()
            with cf.ThreadPoolExecutor(a.parallel_imports) as ex:
                for res in ex.map(lambda f: self.import_file(self.big, f[1], f"shard-{f[0]}"), files):
                    res.pop("done_at")
                    per_import.append(res)
                    last_version = max(last_version, int(res["version"] or 0))
            import_s += time.monotonic() - t0
            for _, path, _ in files:
                path.unlink(missing_ok=True)
            print(f"  imported {min(len(shards), b + batch)}/{len(shards)} shards; import {import_s:.0f}s gen {gen_s:.0f}s", flush=True)
        usage = self.monitor.close(wid)
        ds = self.api.dataset(self.big)
        last_version = max(last_version, int(ds["version"]))
        self.results["big_version_after_import"] = last_version
        # Recorded before the fold wait, so a fold that never finishes still leaves the import's numbers.
        self.record("bulk_import", {
            "rows": a.rows, "profile": a.profile, "shards": len(shards), "shard_rows": a.shard_rows,
            "parallel_imports": a.parallel_imports, "workers": a.workers,
            "generate_s": round(gen_s, 1), "import_s": round(import_s, 1),
            "rows_per_s": round(a.rows / import_s, 1), "raw_mb": round(raw / MB, 1), "gzip_mb": round(gz / MB, 1),
            "raw_mb_per_s": round(raw / MB / import_s, 2), "gzip_mb_per_s": round(gz / MB / import_s, 2),
            "raw_bytes_per_row": round(raw / a.rows, 1),
            "per_import_s_p50": _pct([p["import_s"] for p in per_import], 0.5),
            "per_import_s_max": _pct([p["import_s"] for p in per_import], 1.0),
            "upload_s_total": round(sum(p["upload_s"] for p in per_import), 1),
            "dropped": sum(int(p["dropped"] or 0) for p in per_import),
            "record_count": ds.get("record_count"), "version": ds.get("version"),
            "ingest_parts": self.part_stats(self.big),
            **usage,
            "wall_s_total": round(time.monotonic() - t_all, 1),
        })
        wid = self.monitor.open()
        fold_s = self.wait_ready(self.big, last_version, a.fold_timeout)
        fold_usage = self.monitor.close(wid)
        self.record("fold_after_import", {"ready_s": fold_s, "version": last_version, **fold_usage,
                                          "folds": self.folds(self.big)[-3:]})

    def part_stats(self, name: str) -> dict[str, Any] | None:
        """How many ingest segments the dataset's parts hold, and their rows (fold inputs)."""
        try:
            row = self.stack.psql(
                "SELECT count(*), coalesce(sum(p.rows), 0), coalesce(min(p.rows), 0), coalesce(max(p.rows), 0) "
                f"FROM grad_dataset_parts p JOIN grad_datasets d ON d.id = p.dataset_id WHERE d.name = '{name}'")[0]
        except Exception:  # noqa: BLE001 - no rows column on this revision, or no database access
            return None
        n, total = int(row[0]), int(row[1])
        return {"parts": n, "rows": total, "rows_per_part_mean": round(total / n, 1) if n else None,
                "rows_min": int(row[2]), "rows_max": int(row[3])}

    def step_fold_small(self) -> None:
        a = self.args
        name = f"{self.big}-small"
        path = self.tmp / "small.jsonl.gz"
        generate(self.pool, path, seed=a.seed + 1, start=0, count=a.small_rows, span=a.small_rows, profile=a.profile, procs=a.gen_procs)

        def run() -> dict[str, Any]:
            res = self.import_file(name, path, "small")
            res.pop("done_at")
            ready = self.wait_ready(name, int(res["version"]), a.fold_timeout)
            return {"rows": a.small_rows, **res, "fold_ready_s": ready}

        data = self.measure(run)
        self.created.append(name)
        data["folds"] = self.folds(name)
        path.unlink(missing_ok=True)
        self.record("fold_small", data)

    def step_syncs(self) -> None:
        a = self.args
        per_sync = max(1, round(a.events_per_hour / 60))
        base = a.rows + 10_000_000  # indices past the bulk import (and its update rounds)
        lags: dict[int, float] = {}
        pushed_at: dict[int, float] = {}
        stop = threading.Event()

        def watch() -> None:
            while not stop.is_set():
                try:
                    ds = self.api.dataset(self.big)
                except Exception:  # noqa: BLE001
                    time.sleep(1)
                    continue
                if "ready_version" not in ds:
                    return
                now = time.monotonic()
                for v, t in list(pushed_at.items()):
                    if v not in lags and int(ds["ready_version"]) >= v:
                        lags[v] = round(now - t, 2)
                time.sleep(0.5)

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        pushes: list[dict[str, Any]] = []
        wid = self.monitor.open()
        t_start = time.monotonic()
        for k in range(a.syncs):
            tick = t_start + k * a.sync_interval
            if time.monotonic() < tick:
                time.sleep(tick - time.monotonic())
            start = base + k * per_sync
            now = datetime.now(timezone.utc)
            path = self.tmp / f"sync-{k}.jsonl"
            with open(path, "wb") as fh:
                for rec in tracegen.records(a.seed, start, per_sync, start + per_sync, timestamp=now, profile=a.profile):
                    fh.write((tracegen.dumps(rec) + "\n").encode())
                if k > 0:
                    prev = base + (k - 1) * per_sync
                    for upd in tracegen.records(a.seed, prev, per_sync, 0, updates=0.01):
                        fh.write((tracegen.dumps(upd) + "\n").encode())
            size = path.stat().st_size
            t0 = time.monotonic()
            upload_id = self.api.upload(path)
            ds = self.api.post(f"/v1/datasets/{self.big}/records", {"upload_id": upload_id, "format": "jsonl"})
            took = time.monotonic() - t0
            pushed_at[int(ds["version"])] = t0
            pushes.append({"push_s": round(took, 3), "bytes": size, "version": int(ds["version"]),
                           "page_probe": self.page_probe(f"after sync {k}")})
            path.unlink(missing_ok=True)
        last = pushes[-1]["version"] if pushes else 0
        ready_tail = self.wait_ready(self.big, last, a.fold_timeout) if pushes else None
        time.sleep(1.5)
        stop.set()
        usage = self.monitor.close(wid)
        lag_values = [lags[p["version"]] for p in pushes if p["version"] in lags]
        self.record("syncs", {
            "wall_s": round(time.monotonic() - t_start, 1), "syncs": a.syncs, "interval_s": a.sync_interval, "events_per_sync": per_sync,
            "events_per_hour": a.events_per_hour, "late_scores_per_sync": "1% of the previous sync",
            "push_note": "push_s is the staged push as a client sees it (upload + POST); a server that waits for the push's fold includes that wait",
            "push_s_p50": _pct([p["push_s"] for p in pushes], 0.5), "push_s_p95": _pct([p["push_s"] for p in pushes], 0.95),
            "push_s_max": _pct([p["push_s"] for p in pushes], 1.0),
            "push_mb_per_s": round(sum(p["bytes"] for p in pushes) / MB / max(1e-9, sum(p["push_s"] for p in pushes)), 2),
            "ready_lag_s_p50": _pct(lag_values, 0.5), "ready_lag_s_p95": _pct(lag_values, 0.95), "ready_lag_s_max": _pct(lag_values, 1.0),
            "versions_ready_individually": len(lag_values), "tail_ready_s": ready_tail,
            "folds_during": [f for f in self.folds(self.big) if f["version"] > (pushes[0]["version"] - 1 if pushes else 0)],
            "page_probes": [p["page_probe"] for p in pushes],
            "probe_first_page_s_p50": _pct([p["page_probe"]["first_s"] for p in pushes if "first_s" in p["page_probe"]], 0.5),
            "probe_first_page_s_max": _pct([p["page_probe"]["first_s"] for p in pushes if "first_s" in p["page_probe"]], 1.0),
            **usage,
        })

    def push_file(self, name: str, path: Path) -> dict[str, Any]:
        """A staged push (POST /v1/uploads, PUT, POST records with upload_id): one version."""
        t0 = time.monotonic()
        upload_id = self.api.upload(path)
        ds = self.api.post(f"/v1/datasets/{name}/records", {"upload_id": upload_id})
        return {"push_s": round(time.monotonic() - t0, 3), "version": int(ds["version"])}

    def page_probe(self, label: str) -> dict[str, Any]:
        """API page latency now (first page and the 10th following the cursor), with the head's
        delta size from the catalog: the read path while a delta is active."""
        out: dict[str, Any] = {"label": label}
        try:
            t0 = time.monotonic()
            page = self.api.get(f"/v1/datasets/{self.big}/records?limit=100")
            out["first_s"] = round(time.monotonic() - t0, 4)
            t0 = time.monotonic()
            for _ in range(9):
                if not page.get("next_cursor"):
                    break
                page = self.api.get(f"/v1/datasets/{self.big}/records?limit=100&cursor={urllib.parse.quote(page['next_cursor'])}")
            out["pages_2_to_10_s"] = round(time.monotonic() - t0, 4)
        except ApiError as exc:
            out["error"] = str(exc)[:200]
        try:
            row = self.stack.psql(
                "SELECT v.version, coalesce(df.rows, 0), coalesce(bf.rows, 0), coalesce(bf.bucket_bits, 0) "
                "FROM grad_dataset_versions v JOIN grad_datasets d ON d.id = v.dataset_id "
                "LEFT JOIN grad_dataset_folds df ON df.id = v.delta_fold LEFT JOIN grad_dataset_folds bf ON bf.id = v.base_fold "
                f"WHERE d.name = '{self.big}' AND v.version = d.ready_version")
            if row:
                out.update({"ready_version": int(row[0][0]), "delta_rows": int(row[0][1]), "base_rows": int(row[0][2]),
                            "bucket_bits": int(row[0][3])})
        except Exception:  # noqa: BLE001 - no catalog of folds on this revision
            pass
        return out

    def step_late_scores(self) -> None:
        """Score updates go in as staged pushes of at most --push-rows rows (an import's parser
        skips update rows; dataset.score and eval scoring write them as pushed parts)."""
        a = self.args
        for epoch, label in ((1, "late_scores_round1"), (2, "late_scores_round2")):
            path = self.tmp / f"late-{epoch}.jsonl.gz"
            st = generate(self.pool, path, seed=a.seed, start=0, count=a.rows, span=a.rows, profile=a.profile,
                          procs=a.gen_procs, updates=a.late_fraction, epoch=epoch)
            chunks: list[Path] = []
            with gzip.open(path, "rb") as src:
                out = None
                for k, line in enumerate(src):
                    if k % a.push_rows == 0:
                        if out:
                            out.close()
                        chunks.append(self.tmp / f"late-{epoch}-{len(chunks):04d}.jsonl.gz")
                        out = gzip.open(chunks[-1], "wb", compresslevel=1)
                    out.write(line)
                if out:
                    out.close()
            path.unlink(missing_ok=True)
            before = {(f["kind"], f["version"]) for f in self.folds(self.big)}

            def run() -> dict[str, Any]:
                pushes = [self.push_file(self.big, c) for c in chunks]
                push_s = sum(p["push_s"] for p in pushes)
                ready = self.wait_ready(self.big, max(p["version"] for p in pushes), a.fold_timeout)
                return {"pushes": len(pushes), "push_s": round(push_s, 3), "fold_ready_s": ready,
                        "version": max(p["version"] for p in pushes)}

            data = self.measure(run)
            for c in chunks:
                c.unlink(missing_ok=True)
            new = [f for f in self.folds(self.big) if (f["kind"], f["version"]) not in before]
            data["page_probe"] = self.page_probe(f"after {label}")
            self.record(label, {"updates": st["rows"], "fraction": a.late_fraction, **data,
                                "update_rows_per_s": round(st["rows"] / data["wall_s"], 1),
                                "push_rows_per_s": round(st["rows"] / max(1e-9, data["push_s"]), 1), "new_folds": new})

    def step_filters(self) -> None:
        a = self.args
        ds = self.api.dataset(self.big)
        mid = tracegen.END - timedelta(days=a.months * 30.44 / 2)
        day = {"created_after": mid.strftime("%Y-%m-%dT00:00:00Z"), "created_before": (mid + timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z")}
        cases = [
            ("time_1_day", "selective", day),
            ("score_correctness_ge_0_97", "selective", {"scores": {"correctness": ">=0.97"}}),
            ("env_prod", "broad", {"metadata": {"env": "prod"}}),
            ("score_helpfulness_ge_0_2", "broad", {"scores": {"helpfulness": ">=0.2"}}),
            # A deterministic sample as a saved view (filter.sample; a 422 where unsupported).
            ("sample_100k", "sample", {"sample": {"size": min(100_000, max(1, a.rows // 10)), "seed": 1}}),
        ]
        if a.filters:
            keep = {f.strip() for f in a.filters.split(",") if f.strip()}
            cases = [c for c in cases if c[0] in keep]
        out = []
        for label, kind, body in cases:
            name = f"{self.big}-{label.replace('_', '-')}"[:60]

            def run(body: dict[str, Any] = body, name: str = name) -> dict[str, Any]:
                status, view = self.api.call("POST", f"/v1/datasets/{self.big}/filter", {**body, "name": name})
                ready = self.wait_ready(name, 1, a.fold_timeout) if "ready_version" in view else None
                view = self.api.dataset(name)
                return {"status": status, "view_ready_s": ready, "records": view.get("record_count")}

            try:
                data = self.measure(run)
            except ApiError as exc:
                data = {"error": str(exc)}
            if not a.keep:  # a broad view of a billion rows is most of the dataset again
                try:
                    self.api.call("DELETE", f"/v1/datasets/{name}")
                except ApiError:
                    self.created.append(name)
            data.update({"filter": label, "kind": kind, "source_records": ds.get("record_count")})
            if data.get("records") is not None and ds.get("record_count"):
                data["selectivity"] = round(data["records"] / ds["record_count"], 5)
            out.append(data)
            print(f"  filter {label}: {json.dumps(data)[:300]}", flush=True)
        self.record("filters", {"cases": out})

    def step_pages(self) -> None:
        a = self.args
        first, follow, big_pages = [], [], []
        ds = self.api.dataset(self.big)
        wid = self.monitor.open()
        for _ in range(5):
            t0 = time.monotonic()
            self.api.get(f"/v1/datasets/{self.big}/records?limit=100")
            first.append(time.monotonic() - t0)
        cursor = None
        rows = 0
        for _ in range(a.pages):
            q = f"limit=100" + (f"&cursor={urllib.parse.quote(cursor)}" if cursor else "")
            t0 = time.monotonic()
            page = self.api.get(f"/v1/datasets/{self.big}/records?{q}")
            follow.append(time.monotonic() - t0)
            rows += len(page["data"])
            cursor = page.get("next_cursor")
            if not cursor:
                break
        for _ in range(3):
            t0 = time.monotonic()
            page = self.api.get(f"/v1/datasets/{self.big}/records?limit=1000")
            big_pages.append(time.monotonic() - t0)
        pinned = self.results.get("big_version_after_import")
        pinned_s = None
        pinned_error = None
        if pinned:
            t0 = time.monotonic()
            try:
                self.api.get(f"/v1/datasets/{self.big}/records?limit=100&version={pinned}")
                pinned_s = round(time.monotonic() - t0, 4)
            except ApiError as exc:  # 409 dataset_version_superseded: folded together with later versions
                pinned_error = str(exc)[:200]
        usage = self.monitor.close(wid)
        plans = []
        plan_err = None
        wid = self.monitor.open()
        for _ in range(3):
            t0 = time.monotonic()
            try:
                self.api.post("/v1/runs/plan", {"dataset": self.big, "name": "scale-plan", "recipe": {"kind": "sft", "model": "test/tiny-qwen3"}})
                plans.append(time.monotonic() - t0)
            except ApiError as exc:
                plan_err = str(exc)
                break
        plan_usage = self.monitor.close(wid)
        self.record("pages", {
            "records": ds.get("record_count"),
            "first_page_100_s_p50": _pct(first, 0.5), "first_page_100_s_max": _pct(first, 1.0),
            "cursor_page_100_s_p50": _pct(follow, 0.5), "cursor_page_100_s_p95": _pct(follow, 0.95), "cursor_pages": len(follow),
            "cursor_rows": rows, "page_1000_s_p50": _pct(big_pages, 0.5), "pinned_version": pinned, "pinned_page_100_s": pinned_s, "pinned_error": pinned_error,
            **usage,
        })
        self.record("sample_plan", {"plan_s_p50": _pct(plans, 0.5), "plan_s_max": _pct(plans, 1.0), "error": plan_err, **plan_usage})

    def step_train_read(self) -> None:
        a = self.args
        run = self.api.post("/v1/runs", {"dataset": self.big, "name": "scale-read", "recipe": {"kind": "sft", "model": "test/tiny-qwen3"}})
        job = None
        deadline = time.monotonic() + 120
        while job is None and time.monotonic() < deadline:
            status, claimed = self.api.call("POST", "/v1/trainer-jobs/claim", {"worker_id": "ds-scale-reader", "kinds": ["train"],
                                                                               "capabilities": ["dataset_provider_snapshots"],
                                                                               "device": "cpu", "lease_seconds": 3600}, key=self.stack_trainer_key)
            job = (claimed or {}).get("job")
            if not job:
                time.sleep(1)
        if job is None:
            self.record("train_read", {"error": "no train job claimed in 120 s"})
            return
        out_dir = self.tmp / "train-read"
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True)
        (out_dir / "job.json").write_text(json.dumps(job))
        script = HERE / "train_read.py"
        env = {**os.environ, "PYTHONPATH": str(REPO / "server" / "trainer")}
        wid = self.monitor.open()
        t0 = time.monotonic()
        proc = subprocess.run([a.python, str(script), self.api.base, self.stack_trainer_key, str(out_dir)], env=env,
                              capture_output=True, text=True, timeout=a.fold_timeout * 4)
        usage = self.monitor.close(wid)
        try:
            data = json.loads(proc.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            data = {"error": (proc.stderr or proc.stdout)[-1500:]}
        data.update({"wall_s": round(time.monotonic() - t0, 3), "run": run.get("id"), "pinned_version": run.get("dataset_version"), **usage})
        try:
            self.api.post(f"/v1/runs/{run['id']}/cancel", {})
        except ApiError as exc:
            data["cancel_error"] = str(exc)[:200]
        shutil.rmtree(out_dir, ignore_errors=True)
        self.record("train_read", data)

    def step_export(self) -> None:
        """POST /v1/datasets/{name}/exports per format, polled until its files are listed
        (a full read of the version, written back as files). Skipped where the route is missing."""
        a = self.args
        out = []
        for fmt in [f for f in a.export_formats.split(",") if f]:
            def run(fmt: str = fmt) -> dict[str, Any]:
                job = self.api.post(f"/v1/datasets/{self.big}/exports", {"format": fmt})
                while job["status"] in ("queued", "running"):
                    time.sleep(1)
                    job = self.api.get(f"/v1/datasets/{self.big}/exports/{job['id']}")
                files = job.get("files") or []
                return {"format": fmt, "status": job["status"], "error": job.get("error"), "files": len(files),
                        "rows": sum(int(f.get("rows", 0)) for f in files), "bytes": sum(int(f.get("bytes", 0)) for f in files)}

            try:
                data = self.measure(run)
            except ApiError as exc:
                if exc.status == 404 and "route_not_found" in exc.body:
                    self.note("no dataset exports on this revision")
                    return
                data = {"format": fmt, "error": str(exc)[:400]}
            if data.get("rows") and data.get("wall_s"):
                data["rows_per_s"] = round(data["rows"] / data["wall_s"], 1)
                data["mb_per_s"] = round(data["bytes"] / MB / data["wall_s"], 2)
                data["bytes_per_row"] = round(data["bytes"] / data["rows"], 1)
            out.append(data)
            print(f"  export {fmt}: {json.dumps(data)[:300]}", flush=True)
        self.record("export", {"cases": out})

    def step_compression(self) -> None:
        a = self.args
        n = min(a.compression_rows, a.rows)
        script = HERE / "compression.py"
        proc = subprocess.run([a.python, str(script), "--rows", str(n), "--seed", str(a.seed), "--profile", a.profile,
                               "--span-rows", str(a.rows), "--tmp", str(self.tmp / "compression")],
                              capture_output=True, text=True, timeout=7200)
        try:
            data = json.loads(proc.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            data = {"error": (proc.stderr or proc.stdout)[-1500:]}
        ds = self.api.dataset(self.big)
        stored = self.stored_bytes(self.big)
        data["stack_stored"] = stored
        rc = ds.get("record_count") or 0
        if rc and stored.get("folds"):
            latest_base = [f for f in stored["folds"] if f["kind"] == "base"]
            if latest_base:
                data["stack_base_bytes_per_row"] = round(latest_base[-1]["bytes"] / max(1, latest_base[-1]["rows"]), 1)
        if rc and stored.get("parts"):
            data["stack_parts_bytes_per_record"] = round(stored["parts"]["bytes"] / rc, 1)
        self.record("compression", data)

    def cleanup(self) -> None:
        for name in [*self.created, self.big]:
            try:
                self.api.call("DELETE", f"/v1/datasets/{name}")
            except ApiError as exc:
                if exc.status != 404:
                    self.note(f"delete {name}: {exc}")
        self.pool.shutdown(cancel_futures=True)


STEPS = ["import", "fold-small", "syncs", "late-scores", "filters", "pages", "train-read", "export", "compression"]


def summarize(results: dict[str, Any]) -> str:
    s = results["steps"]
    lines = [f"# Dataset scale run: {results['meta'].get('rows'):,} rows ({results['meta'].get('profile')})", "",
             f"grad {results['meta'].get('commit')} on {results['meta'].get('host')}; S3: {results['meta'].get('s3')}; "
             f"{results['meta'].get('workers')} import workers. All numbers **measured** on this stack.", "",
             "| Step | Wall s | Rows | Rows/s | MB/s | S3 sent MB | Peak RSS MB (api / worker) | Notes |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]

    def row(name: str, d: dict[str, Any], rows: Any = "", rps: Any = "", mbps: Any = "", note: str = "") -> None:
        peak = d.get("peak_rss_mb", {})
        sent = d.get("s3_sent_mb", d.get("host_rx_mb", ""))
        lines.append(f"| {name} | {d.get('wall_s', d.get('import_s', ''))} | {rows} | {rps} | {mbps} | {sent} | "
                     f"{peak.get('api', '')} / {peak.get('worker', '')} | {note} |")

    if "bulk_import" in s:
        d = s["bulk_import"]
        row("bulk import", {**d, "wall_s": d["import_s"]}, d["rows"], d["rows_per_s"], d["raw_mb_per_s"],
            f"{d['raw_bytes_per_row']} B/row raw JSON; gzip in {d['gzip_mb']} MB")
    if "fold_after_import" in s:
        d = s["fold_after_import"]
        row("fold after import", {**d, "wall_s": d["ready_s"]}, note=f"{len(d.get('folds', []))} folds shown")
    if "fold_small" in s:
        d = s["fold_small"]
        row("small dataset push + fold", d, d["rows"], note=f"fold ready {d.get('fold_ready_s')} s")
    if "syncs" in s:
        d = s["syncs"]
        row("minute syncs", d, d["events_per_sync"] * d["syncs"],
            note=f"push p50 {d['push_s_p50']} s, ready lag p50/max {d['ready_lag_s_p50']}/{d['ready_lag_s_max']} s")
    for k in ("late_scores_round1", "late_scores_round2"):
        if k in s:
            d = s[k]
            kinds = ",".join(f["kind"] for f in d.get("new_folds", []))
            row(k.replace("_", " "), d, d["updates"], d["update_rows_per_s"],
                note=f"{d.get('pushes')} pushes in {d.get('push_s')} s, fold ready {d.get('fold_ready_s')} s, folds: {kinds or 'n/a'}")
    for c in s.get("filters", {}).get("cases", []):
        row(f"filter {c['filter']} ({c['kind']})", c, c.get("records", ""), note=c.get("error", f"selectivity {c.get('selectivity')}"))
    if "pages" in s:
        d = s["pages"]
        row("API pages", d, note=f"first p50 {d['first_page_100_s_p50']} s, cursor p50/p95 {d['cursor_page_100_s_p50']}/{d['cursor_page_100_s_p95']} s, 1000-row p50 {d['page_1000_s_p50']} s")
    if "sample_plan" in s:
        d = s["sample_plan"]
        row("run plan sample", d, note=f"p50 {d['plan_s_p50']} s {d.get('error') or ''}")
    if "train_read" in s:
        d = s["train_read"]
        row("training read", d, d.get("rows", ""), d.get("rows_per_s", ""), d.get("mb_per_s", ""),
            d.get("error", f"load {d.get('load_s')} s, iterate {d.get('iterate_s')} s, reader RSS {d.get('reader_peak_rss_mb')} MB")[:300])
    for c in s.get("export", {}).get("cases", []):
        row(f"export {c['format']}", c, c.get("rows", ""), c.get("rows_per_s", ""), c.get("mb_per_s", ""),
            c.get("error") or f"{c.get('files')} files, {c.get('bytes_per_row')} B/row")
    if "compression" in s:
        d = s["compression"]
        lines += ["", "## Compression (bytes per row, same records)", ""]
        for k, v in d.items():
            if isinstance(v, (int, float, str)):
                lines.append(f"- {k}: {v}")
        if "columns" in d:
            lines += ["", "| Column | bytes/row (ingest, id_hash-sorted) | bytes/row (time-sorted) |", "| --- | --- | --- |"]
            for col, v in d["columns"].items():
                lines.append(f"| {col} | {v.get('ingest')} | {v.get('time_sorted')} |")
    jobs = results.get("dataset_jobs") or []
    if jobs:
        lines += ["", "## Dataset jobs (from the catalog; bytes are the S3 bytes sent while the job ran)", "",
                  "| Job | Op | Fold | Bits | Split | Rows out | Queue s | Run s | S3 sent MB | Worker rchar MB | Worker peak RSS MB | Overlap |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for j in jobs:
            lines.append(f"| {j['id'][-8:]} {j.get('dataset', '')} | {j['op']} {j.get('mode') or ''} | {j.get('fold_kind', '')} | "
                         f"{j.get('bucket_bits', '')} | {'yes' if j.get('split') else ''} | {j.get('rows', '')} | {j.get('queue_s', '')} | "
                         f"{j.get('run_s', '')} | {j.get('s3_sent_mb', '')} | {j.get('worker_rchar_mb', '')} | {j.get('peak_worker_rss_mb', '')} | "
                         f"{'yes' if j.get('overlapping') else ''} |")
    if results.get("worker_containers"):
        lines += ["", f"Worker containers ({json.dumps(results['meta'].get('worker_limits'))}):", ""]
        for w in results["worker_containers"]:
            lines.append(f"- {w.get('name')}: OOM kills {w.get('oom_kills')} (since its last restart), restarts {w.get('restarts')}, "
                         f"memory.peak {w.get('memory_peak_mb')} MB, {w.get('status')}"
                         + (" — **restarted: check kernel-oom.log**" if w.get("restarts") else ""))
    lines += ["", f"Peak RSS over the whole run (MB): {json.dumps(results.get('peak_rss_mb', {}))}"]
    if results.get("notes"):
        lines += ["", "Notes:", *[f"- {n}" for n in results["notes"]]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--profile", choices=sorted(tracegen.PROFILES), default="small")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--months", type=float, default=6.0)
    ap.add_argument("--steps", default=",".join(STEPS), help=f"comma-separated subset of {','.join(STEPS)}")
    ap.add_argument("--dataset", default="scale-big")
    ap.add_argument("--shard-rows", type=int, default=1_000_000)
    ap.add_argument("--batch-shards", type=int, default=4, help="shards generated before their imports start")
    ap.add_argument("--parallel-imports", type=int, default=2)
    ap.add_argument("--gen-procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--small-rows", type=int, default=100_000)
    ap.add_argument("--syncs", type=int, default=5)
    ap.add_argument("--sync-interval", type=float, default=60.0)
    ap.add_argument("--events-per-hour", type=int, default=1_000_000)
    ap.add_argument("--late-fraction", type=float, default=0.01)
    ap.add_argument("--push-rows", type=int, default=200_000, help="rows per staged push (the API's limit is 200k)")
    ap.add_argument("--major-ratio", type=float, default=0.015, help="GRAD_DATASET_MAJOR_FOLD_RATIO for a stack started here")
    ap.add_argument("--fold-interval", type=float, default=None, help="GRAD_DATASET_FOLD_INTERVAL_SECONDS for a stack started here")
    ap.add_argument("--pages", type=int, default=50)
    ap.add_argument("--filters", help="only these filter cases, comma-separated (time_1_day, score_correctness_ge_0_97, "
                    "env_prod, score_helpfulness_ge_0_2, sample_100k); default all")
    ap.add_argument("--export-formats", default="parquet,jsonl", help="formats the export step exports, comma-separated")
    ap.add_argument("--compression-rows", type=int, default=200_000)
    ap.add_argument("--fold-timeout", type=float, default=7200)
    ap.add_argument("--tmp", default=os.path.join(os.environ.get("TMPDIR", "/tmp"), "grad-ds-scale"))
    ap.add_argument("--out", default="ds-scale-results")
    ap.add_argument("--keep", action="store_true", help="keep the datasets (and a stack started here) at the end")
    # The stack: start one here (default) or use a running one.
    ap.add_argument("--base-url")
    ap.add_argument("--api-key", default=os.environ.get("GRAD_API_KEY"))
    ap.add_argument("--trainer-key", default=os.environ.get("TRAINER_API_KEY"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--s3-bucket")
    ap.add_argument("--s3-region")
    ap.add_argument("--s3-memory", default="4g")
    ap.add_argument("--data-dir", help="SeaweedFS data and worker scratch (default: TMPDIR)")
    ap.add_argument("--workspace", default="ws_dsscale")
    ap.add_argument("--python", default=os.environ.get("GRAD_TRAINER_PYTHON") or sys.executable)
    ap.add_argument("--worker-cpus", help="run each worker in a container with this CPU limit (docker --cpus), e.g. 2")
    ap.add_argument("--worker-memory", help="... and this memory limit (docker --memory), e.g. 2g")
    ap.add_argument("--worker-image", help="the workers' container image (default python:<the venv's version>-slim)")
    args = ap.parse_args(argv)
    # SIGTERM (a VM runner or timeout stopping the run) still saves results and tears down.
    def _stop(*_: Any) -> None:
        STOP.set()
        sys.exit(143)

    signal.signal(signal.SIGTERM, _stop)
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = set(steps) - set(STEPS)
    if unknown:
        ap.error(f"unknown steps: {sorted(unknown)}")

    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    stack = None
    if args.base_url:
        api = Api(args.base_url, args.api_key)

        class External:
            def psql(self, sql: str) -> list[list[str]]:
                raise RuntimeError("no database access")

            def pids(self) -> dict[str, list[int]]:
                return {}

        stack = External()
        trainer_key = args.trainer_key
        s3_pid = None
    else:
        from stack import Stack  # noqa: PLC0415

        server_env = {"GRAD_DATASET_MAJOR_FOLD_RATIO": str(args.major_ratio)}
        if args.fold_interval is not None:
            server_env["GRAD_DATASET_FOLD_INTERVAL_SECONDS"] = str(args.fold_interval)
        out = Path(args.out)
        stack = Stack(workers=args.workers, s3_bucket=args.s3_bucket, s3_region=args.s3_region, s3_memory=args.s3_memory,
                      workspace=args.workspace, python=args.python, log_dir=out / "logs", server_env=server_env,
                      data_dir=Path(args.data_dir) if args.data_dir else None,
                      worker_limits=({"cpus": args.worker_cpus or "2", "memory": args.worker_memory or "2g", "image": args.worker_image}
                                     if (args.worker_cpus or args.worker_memory) else None))
        api = Api(stack.base_url, "grad_ds_scale_admin_key")
        trainer_key = "grad_ds_scale_trainer_key"
        s3_pid = (stack.pids().get("s3") or [None])[0]
        print(json.dumps(stack.info()), flush=True)
    monitor = Monitor(stack.pids, s3_pid=s3_pid)
    monitor.start()
    run = Run(args, api, monitor, stack)
    run.stack_trainer_key = trainer_key
    watcher = JobWatcher(stack, monitor)
    watcher.start()
    run.results["meta"] = {"rows": args.rows, "profile": args.profile, "seed": args.seed, "commit": commit,
                           "host": f"{platform.node()} {os.cpu_count()} CPUs",
                           "s3": (args.s3_bucket and f"s3://{args.s3_bucket}") or ("external" if args.base_url else "SeaweedFS (local)"),
                           "workers": args.workers, "steps": steps, "started_at": datetime.now(timezone.utc).isoformat(),
                           "args": {k: v for k, v in vars(args).items() if k not in ("api_key", "trainer_key")}}
    rc = 0
    try:
        for step in steps:
            try:
                getattr(run, "step_" + step.replace("-", "_"))()
            except Exception as exc:  # noqa: BLE001 - record and go on with the next step
                rc = 1
                run.record(f"{step}_error", {"error": f"{type(exc).__name__}: {exc}"[:2000]})
                if step == "import":
                    break
    finally:
        run.results["peak_rss_mb"] = {k: round(v, 1) for k, v in monitor.peak_all.items()}
        watcher.stop_event.set()
        if watcher.available:
            try:
                watcher.poll()
            except Exception:  # noqa: BLE001
                pass
        run.results["dataset_jobs"] = watcher.report()
        if hasattr(stack, "worker_report"):
            report = stack.worker_report()
            if any("oom_kills" not in w for w in report) and getattr(watcher, "worker_snapshot", None):
                report = watcher.worker_snapshot  # the containers are already gone: the last snapshot
            run.results["worker_containers"] = report
            run.results["meta"]["worker_limits"] = stack.worker_limits
        run.results["meta"]["finished_at"] = datetime.now(timezone.utc).isoformat()
        if run.has_folds is False:
            run.note("this revision has no folds (no ready_version): fold steps report None")
        run.save()
        Path(args.out, "results.md").write_text(summarize(run.results))
        if not args.keep:
            run.cleanup()
        else:
            run.pool.shutdown(cancel_futures=True)
        monitor.stop_event.set()
        if stack is not None and hasattr(stack, "close") and not args.keep:
            stack.close()
        shutil.rmtree(args.tmp, ignore_errors=True)
    print(Path(args.out, "results.md").read_text())
    return rc


if __name__ == "__main__":
    sys.exit(main())
