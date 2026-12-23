"""Worker telemetry: an optional Prometheus /metrics endpoint and the few live
numbers each heartbeat carries to grad-server (phase, tokens/s, GPU memory and
utilisation), so workers that can't be scraped still show up in its
``grad_worker_*`` gauges.

``/metrics`` needs ``prometheus_client`` and is served only when
``GRAD_WORKER_METRICS_PORT`` is set. GPU numbers come from NVML (``pynvml``)
when it is installed and a GPU is present, else from torch's allocator.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from typing import Any, Callable, Iterator

from .devices import active_accelerator

PHASES = (
    "idle",
    "starting",
    "loading_model",
    "training",
    "evaluating",
    "checkpointing",
    "uploading",
    "completing",
    "importing",
)

_STEP_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120)
_SLOW_BUCKETS = (0.5, 1, 5, 15, 30, 60, 120, 300, 600, 1800)


_NVML: list[Any] = []  # [module or None] once probed

#: Setup steps a job's report names, in this order (anything else is "other").
SETUP_STEPS = {
    "dataset": "dataset download",
    "resume": "checkpoint download",
    "base_artifact": "starting adapter download",
    "model_download": "model download",
    "model_load": "loading the weights",
    "tokenize": "tokenizing",
    "adapter": "adapter setup",
    "reference": "scoring the reference",
    "first_step": "first step",
}

_SETUP = threading.local()
_progress = [0]


def note_progress() -> None:
    """Marks one unit of setup work done (a feature batch, a teacher generation). The worker's
    load watchdog counts these as progress when no bytes move (a long pass on the GPU)."""
    _progress[0] += 1


def progress_ticks() -> int:
    return _progress[0]


@contextlib.contextmanager
def setup_step(name: str) -> Iterator[None]:
    """Times one step of a job's setup (``SETUP_STEPS``) into the thread's
    ``recording_setup``; a no-op outside one (tests, tools)."""
    started = time.monotonic()
    hook = getattr(_SETUP, "hook", None)
    if hook is not None:
        hook(name, False)
    try:
        yield
    finally:
        steps = getattr(_SETUP, "steps", None)
        if steps is not None:
            steps[name] = steps.get(name, 0.0) + time.monotonic() - started
        if hook is not None:
            hook(name, True)


@contextlib.contextmanager
def recording_setup(hook: Callable[[str, bool], None] | None = None) -> Iterator[dict[str, float]]:
    """Collects the ``setup_step`` seconds of the job running on this thread. ``hook(name, done)``
    runs as each step starts (False) and ends (True)."""
    steps: dict[str, float] = {}
    _SETUP.steps, _SETUP.hook = steps, hook
    try:
        yield steps
    finally:
        _SETUP.steps, _SETUP.hook = None, None


def setup_summary(total_s: float, steps: dict[str, float]) -> str:
    """``Ready to train in 41 s: model download 20.1 s, ...`` (steps of at least 0.1 s)."""
    parts = [(SETUP_STEPS[k], v) for k, v in steps.items() if k in SETUP_STEPS]
    parts.sort(key=lambda p: list(SETUP_STEPS.values()).index(p[0]))
    other = total_s - sum(v for _, v in parts)
    shown = [f"{label} {v:.1f} s" for label, v in parts + [("other", other)] if v >= 0.1]
    return f"Ready to train in {total_s:.1f} s" + (f": {', '.join(shown)}" if shown else "")


def _nvml() -> Any | None:
    """pynvml, initialised once; None without the package or a driver."""
    if not _NVML:
        try:
            import pynvml  # type: ignore[import-not-found]

            pynvml.nvmlInit()
            _NVML.append(pynvml)
        except Exception:
            _NVML.append(None)
    return _NVML[0]


def gpu_stats() -> list[dict[str, float]]:
    """Per-GPU ``{"utilization", "memory_used_bytes"}`` (utilization 0-1, or -1
    when unknown); empty without a GPU."""
    requested = (os.environ.get("GRAD_TRAINER_DEVICE") or "auto").partition(":")[0]
    if requested == "cpu":
        return []
    nvml = _nvml() if requested in ("auto", "cuda") else None
    if nvml is not None:
        try:
            out = []
            for i in range(nvml.nvmlDeviceGetCount()):
                handle = nvml.nvmlDeviceGetHandleByIndex(i)
                util = nvml.nvmlDeviceGetUtilizationRates(handle)
                mem = nvml.nvmlDeviceGetMemoryInfo(handle)
                out.append(
                    {"utilization": float(util.gpu) / 100.0, "memory_used_bytes": float(mem.used)}
                )
            if out:
                return out
        except Exception:
            pass
    try:
        import torch

        active = active_accelerator(torch)
        if active is None:
            return []
        api, runtime = active
        if api == "mps":
            return [{"utilization": -1.0, "memory_used_bytes": float(runtime.current_allocated_memory())}]
        return [
            {"utilization": -1.0, "memory_used_bytes": float(runtime.memory_allocated(i))}
            for i in range(runtime.device_count())
        ]
    except Exception:
        return []


class WorkerTelemetry:
    """Thread-safe live state of one worker; optionally exported on /metrics."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        gpus: Callable[[], list[dict[str, float]]] = gpu_stats,
    ) -> None:
        self._clock = clock
        self._gpus = gpus
        self._lock = threading.Lock()
        self.phase = "idle"
        self.tokens_per_second = 0.0
        self._last_step: tuple[float, float] | None = None  # (time, tokens)
        self._prom: dict[str, Any] | None = None
        self.server: Any = None

    # -- state -------------------------------------------------------------

    def set_phase(self, phase: str) -> None:
        phase = phase if phase in PHASES else "idle"
        with self._lock:
            self.phase = phase
            if phase in ("idle", "starting"):
                self._last_step = None
                self.tokens_per_second = 0.0
        if self._prom:
            for p in PHASES:
                self._prom["phase"].labels(phase=p).set(1 if p == phase else 0)

    def observe_step(self, tokens: float | None) -> None:
        """A training step reported ``tokens`` (cumulative for the attempt)."""
        now = self._clock()
        seconds = None
        with self._lock:
            self.phase = "training"
            if isinstance(tokens, (int, float)):
                if self._last_step is not None:
                    t0, k0 = self._last_step
                    seconds = now - t0
                    if seconds > 0 and tokens >= k0:
                        self.tokens_per_second = (tokens - k0) / seconds
                self._last_step = (now, float(tokens))
        if self._prom:
            self.set_phase("training")
            self._prom["steps"].inc()
            if seconds is not None:
                self._prom["step_seconds"].observe(seconds)

    def observe_checkpoint(
        self, seconds: float | None, *, reason: str = "periodic", ok: bool = True
    ) -> None:
        """A checkpoint saved (``ok``, taking ``seconds``) or lost; ``reason`` is
        ``periodic`` or ``emergency`` (saved because compute is being reclaimed)."""
        if self._prom:
            self._prom["checkpoints"].labels(reason=reason, result="ok" if ok else "failed").inc()
            if ok and seconds is not None:
                self._prom["checkpoint_seconds"].observe(seconds)

    def observe_upload(self, kind: str, size_bytes: int, seconds: float) -> None:
        if self._prom:
            self._prom["upload_bytes"].labels(kind=kind).inc(size_bytes)
            self._prom["upload_seconds"].labels(kind=kind).observe(seconds)

    def observe_setup(self, steps: dict[str, float]) -> None:
        """A job's setup, up to its first training step (``SETUP_STEPS`` plus ``total``)."""
        if self._prom:
            for step, seconds in steps.items():
                if step in SETUP_STEPS or step == "total":
                    self._prom["setup_seconds"].labels(step=step).observe(seconds)

    def observe_job(self, kind: str, status: str) -> None:
        if self._prom:
            self._prom["jobs"].labels(kind=kind, status=status).inc()

    def heartbeat_stats(self) -> dict[str, Any]:
        """The ``stats`` object of a heartbeat."""
        with self._lock:
            stats: dict[str, Any] = {
                "phase": self.phase,
                "tokens_per_second": round(self.tokens_per_second, 3),
            }
        gpus = self._gpus()
        if gpus:
            stats["gpu_memory_used_bytes"] = sum(g["memory_used_bytes"] for g in gpus)
            known = [g["utilization"] for g in gpus if g["utilization"] >= 0]
            if known:
                stats["gpu_utilization"] = min(1.0, max(0.0, sum(known) / len(known)))
        return stats

    # -- /metrics -------------------------------------------------------------

    def serve(self, port: int, host: str = "0.0.0.0") -> Any:
        """Starts the /metrics endpoint (needs prometheus_client)."""
        try:
            import prometheus_client as prom
            from prometheus_client.core import GaugeMetricFamily
        except ImportError as exc:  # pragma: no cover - the images install it
            raise RuntimeError(
                "GRAD_WORKER_METRICS_PORT needs the prometheus_client package."
            ) from exc

        registry = prom.CollectorRegistry()
        prom.ProcessCollector(registry=registry)
        prom.PlatformCollector(registry=registry)
        telemetry = self

        class _Live:
            def collect(self) -> Any:
                tps = GaugeMetricFamily(
                    "grad_trainer_tokens_per_second", "Tokens per second over the last step."
                )
                tps.add_metric([], telemetry.tokens_per_second)
                yield tps
                util = GaugeMetricFamily(
                    "grad_trainer_gpu_utilization_ratio", "GPU utilisation (0-1).", labels=["gpu"]
                )
                mem = GaugeMetricFamily(
                    "grad_trainer_gpu_memory_used_bytes", "GPU memory in use.", labels=["gpu"]
                )
                for i, g in enumerate(telemetry._gpus()):
                    if g["utilization"] >= 0:
                        util.add_metric([str(i)], g["utilization"])
                    mem.add_metric([str(i)], g["memory_used_bytes"])
                yield util
                yield mem

        registry.register(_Live())  # type: ignore[arg-type]
        self._prom = {
            "phase": prom.Gauge(
                "grad_trainer_phase", "1 for the worker's current phase.", ["phase"], registry=registry
            ),
            "steps": prom.Counter("grad_trainer_steps", "Training steps reported.", registry=registry),
            "step_seconds": prom.Histogram(
                "grad_trainer_step_duration_seconds",
                "Time between reported training steps.",
                buckets=_STEP_BUCKETS,
                registry=registry,
            ),
            "checkpoint_seconds": prom.Histogram(
                "grad_trainer_checkpoint_duration_seconds",
                "Time to bundle, upload and register a checkpoint.",
                buckets=_SLOW_BUCKETS,
                registry=registry,
            ),
            "checkpoints": prom.Counter(
                "grad_trainer_checkpoints",
                "Checkpoints this worker saved or lost, by reason (periodic, emergency) and result (ok, failed).",
                ["reason", "result"],
                registry=registry,
            ),
            "upload_bytes": prom.Counter(
                "grad_trainer_upload_bytes", "Bytes uploaded, by kind.", ["kind"], registry=registry
            ),
            "upload_seconds": prom.Histogram(
                "grad_trainer_upload_duration_seconds",
                "Upload time, by kind (checkpoint, artifact).",
                ["kind"],
                buckets=_SLOW_BUCKETS,
                registry=registry,
            ),
            "setup_seconds": prom.Histogram(
                "grad_trainer_setup_duration_seconds",
                "A train job's setup up to its first step, by step (dataset, resume, base_artifact, "
                "model_download, model_load, tokenize, adapter, reference, first_step, total).",
                ["step"],
                buckets=_SLOW_BUCKETS,
                registry=registry,
            ),
            "jobs": prom.Counter(
                "grad_trainer_jobs", "Jobs this worker finished, by kind and status.", ["kind", "status"], registry=registry
            ),
        }
        self.set_phase(self.phase)
        self.server, _thread = prom.start_http_server(port, addr=host, registry=registry)
        return self.server

    def close(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None
