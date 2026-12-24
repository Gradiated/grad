"""Local SFT execution policy. The recipe and effective optimizer batch stay unchanged."""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sqlite3
from contextlib import closing
from pathlib import Path

from .devices import token_budget

GIB = 1 << 30


class Measurements:
    """Optional local hints. Only hashes, token budgets and timing aggregates persist."""

    def __init__(self, args, device, config):
        self.path = args.get("performance_db")
        keys = ("model", "template_revision", "adapter", "mlx_bits", "gradient_checkpointing")
        host = (args.get("grad_version"), platform.machine(), device.id, device.name, device.memory_gib,
                os.cpu_count(), os.getenv("OMP_NUM_THREADS"), args.get("engine"), os.getenv("GRAD_MODEL_PATHS"))
        identity = (host, {k: config.get(k) for k in keys})
        self.key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def get(self, kind):
        if not self.path:
            return None
        try:
            with closing(sqlite3.connect(Path(self.path).as_uri() + "?mode=ro", uri=True, timeout=0)) as db:
                row = db.execute("SELECT value FROM samples WHERE host=? AND kind=?", (self.key, kind)).fetchone()
                if row and isinstance(row[0], (float, int)) and 0 < row[0] < 1e9:
                    return row[0]
        except (ValueError, sqlite3.Error):
            pass
        return None

    def save(self, kind, value):
        if not self.path or not math.isfinite(value) or value <= 0:
            return False
        try:
            with closing(sqlite3.connect(self.path, timeout=0.25)) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS samples(host TEXT, kind TEXT, value REAL, PRIMARY KEY(host,kind))")
                db.execute("INSERT OR REPLACE INTO samples VALUES(?,?,?)", (self.key, kind, value))
            return True
        except sqlite3.Error:
            return False


def _length(data):
    return max(1, data.get("longest_capped_tokens", data["longest_tokens"]))


def rate_key(resolved, budget):
    config = resolved["resolved_config"]
    length = _length(resolved["local_data"])
    return f"rate/{config['batch_size']}/{budget}/{int(length).bit_length()}"


def _precision(config, mlx, accelerator):
    """Approximate resident bytes per parameter, including quantization metadata."""
    if mlx:
        if bits := config.get("mlx_bits"):
            return f"mlx-{bits}bit", bits / 8 + .15
        return "mlx-native", 2
    if (config.get("adapter") or {}).get("quantization") == "nf4":
        return "nf4", .75
    return ("mixed", 2) if accelerator else ("fp32", 4)


def _budget(args, config, samples, longest, cap):
    if args.get("engine") == "mlx":
        return "one example at a time", None
    if override := args.get("micro_batch_tokens") or config.get("micro_batch_tokens"):
        return "explicit", override
    calibrated = samples.get("calibration")
    if calibrated and 1 <= calibrated <= cap and longest <= 256 and config["batch_size"] <= 4:
        return "calibration", int(calibrated)
    return "machine estimate", cap


def record_run(samples, resolved, elapsed):
    """Include setup and export in elapsed time. RSS is meaningful for CPU runs only."""
    key = rate_key(resolved, resolved["local_plan"]["micro_batch_tokens"])
    samples.save(key, resolved["estimated_tokens"] / max(.001, elapsed))
    if resolved["device"]["id"] == "cpu" and os.name == "posix":
        import resource
        import sys

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        samples.save("rss/" + key, peak / GIB if sys.platform == "darwin" else peak / (1 << 20))


def recommend(args, device, resolved, samples):
    config, data = resolved["resolved_config"], resolved["local_data"]
    mlx = args.get("engine") == "mlx"
    accelerator = device.id not in ("mps", "cpu")
    precision, width = _precision(config, mlx, accelerator)
    billions = data.get("parameters_b") or 1
    # Advisory working set, including a fixed workspace, optimizer and activation margin.
    # A single long example is never split to meet the chunk budget.
    fixed = (2 if device.id == "cpu" else 1) + billions * 1e9 * width / GIB
    available = device.memory_gib if accelerator else (args.get("local_memory_bytes") or 0) / GIB
    if device.id == "mps" and device.memory_gib:
        available = min(available or device.memory_gib, device.memory_gib)
    per_token = math.sqrt(billions) * (0.0004 if mlx or accelerator else 0.0008)
    longest = _length(data)
    cap = token_budget(billions, device.id)
    if available:
        while cap > 512 and fixed + cap * per_token > .85 * available:
            cap //= 2
    source, budget = _budget(args, config, samples, longest, cap)
    batch_tokens = longest if mlx else max(longest, min(longest * config["batch_size"], budget))
    previous_peak = samples.get("rss/" + rate_key(resolved, budget))
    estimated = max(previous_peak or 0, fixed + batch_tokens * per_token)
    fit = "unknown"
    if available:
        fit = "likely fits"
        if estimated > .85 * available:
            fit = "tight" if estimated <= available else "over budget"
    if fit in ("tight", "over budget"):
        hint = "Try --engine mlx --mlx-bits 4 on supported Mac models." if device.id == "mps" and precision != "mlx-4bit" else "Try a smaller model or shorter examples."
        resolved["warnings"].append(f"Estimated memory is {fit} for {available:.1f} GiB available. {hint}")
    if data["estimated_truncated"]:
        resolved["warnings"].append("Some examples may be truncated. Review sequence lengths before training.")
    rate = samples.get(rate_key(resolved, budget))
    return dict(previous_peak_rss_gib=round(previous_peak, 2) if previous_peak else None,
                engine="mlx" if mlx else "torch", precision=precision, source=source, micro_batch_tokens=budget,
                available_gib=round(available, 2) if available else None, estimated_gib=round(estimated, 2), fit=fit,
                estimated_seconds=math.ceil(resolved["estimated_tokens"] / rate) if rate else None)
