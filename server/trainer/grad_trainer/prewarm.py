"""Compile the GPU kernels the first training step needs before a job arrives.

Qwen3.5+ models run their Gated DeltaNet layers on flash-linear-attention's (``fla-core``) Triton
kernels. Triton compiles and autotunes them the first time a process uses each shape, which
holds a cold worker's first step for about two minutes. Its cache (``TRITON_CACHE_DIR``,
including fla's autotuning results) persists on the worker's cache volume, so one
compilation per worker is enough.

``grad-trainer`` starts ``python -m grad_trainer.prewarm`` in the background when a GPU worker
starts (see ``Prewarm``). The subprocess runs a tiny Qwen3.5 text model (transformers' code, random
weights, the catalog's head layouts) forward and backward the way training does (bf16, padded
rows), then writes a marker so later starts on the same cache skip it. The worker keeps polling
for jobs while it runs. A train job lets it go on through the model download and load and stops it
at the first step, so a job never trains beside it. A stopped prewarm leaves every kernel it
finished in the cache.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import site
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import logs

Shape = tuple[int, int, int, int]

#: (linear_num_key_heads, linear_num_value_heads, linear_key_head_dim, linear_value_head_dim) of
#: the catalog's Gated DeltaNet models: 16/16 (Qwen3.5-0.8B, 2B), 16/32 (Qwen3.5-4B, 9B) and
#: 16/48 (Qwen3.8-27B). The kernels compile per head layout, not per hidden size.
SHAPES: tuple[Shape, ...] = ((16, 16, 128, 128), (16, 32, 128, 128), (16, 48, 128, 128))

#: Measured on an H100 (fla-core 0.6.0, Triton 3.9.0), cold, what compiles where:
#: - every kernel, per head layout: about 2 minutes, and the state kernels again (about 35 s) with
#:   the recurrent-state output transformers adds when the text config's ``use_cache`` is on (the
#:   default, unless gradient checkpointing turns it off);
#: - the q/k L2 norm, per ``ceil(tokens * key heads / 65536)``: about 20 s each. A micro-batch holds
#:   at most 16,384 tokens (default_micro_batch_tokens) and every catalog model has 16 key heads,
#:   so 1 to 4;
#: - the gate cumsum, per number of rows and value heads: about 3 s each.
#: The sequence length itself never recompiles.
ROWS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 16, 32)
L2NORM_TOKENS: tuple[int, ...] = (8192, 12288, 16384)


Run = tuple[Shape, int, int, bool]


def passes(shapes: Sequence[Shape] = SHAPES) -> list[Run]:
    """(head layout, rows, tokens per row, use_cache) to run, head layouts first, so a warm-up stopped
    part way (a job arrived) has done what saves the most."""
    # The uncached batch must be large enough to exercise the training convolution.
    runs = [(shape, 2, 512 if use_cache else 4096, use_cache) for shape in shapes for use_cache in (True, False)]
    runs += [(shapes[0], 1, tokens, False) for tokens in L2NORM_TOKENS]
    runs += [(shape, rows, 64, False) for shape in shapes for rows in ROWS if rows != 2]
    return runs

#: Bump to rewarm every worker when the warm-up itself changes.
VERSION = 4

_PACKAGES = ("torch", "triton", "fla-core", "transformers")
_MODULES = ("torch", "triton", "fla", "transformers")  # what those packages import as
_STOP_WAIT_S = 5.0
#: Like the local workspace's worker: ``-I`` keeps the launch directory off ``sys.path``, and the
#: package loads from this file's tree, not whatever ``-m`` would find. ``_child_path`` adds back
#: the configured paths the worker imports its torch, triton and fla from.
_ENTRY_POINT = (
    "import json, sys; root, path = sys.argv.pop(1), json.loads(sys.argv.pop(1)); "
    "sys.path[:0] = [root, *path]; import grad_trainer.prewarm as p; sys.path.remove(root); sys.exit(p.main())"
)
#: The warm-up downloads nothing and talks to no server, so it gets no credentials.
_SECRET_ENV = ("TOKEN", "SECRET", "PASSWORD", "API_KEY", "ACCESS_KEY", "CREDENTIAL")


def triton_cache_dir(env: Mapping[str, str] | None = None) -> Path | None:
    """Triton's kernel cache directory (``TRITON_CACHE_DIR``, else ``$TRITON_HOME/.triton/cache``,
    else ``~/.triton/cache``); None when the home directory cannot be resolved."""
    source = os.environ if env is None else env
    raw = source.get("TRITON_CACHE_DIR", "").strip()
    if raw:
        return Path(raw)
    triton_home = source.get("TRITON_HOME", "").strip()
    try:
        base = Path(triton_home) if triton_home else Path.home()
    except RuntimeError:
        return None
    return base / ".triton" / "cache"


def cache_entries(cache_dir: Path | None) -> int | None:
    """How many entries Triton's cache holds (one directory per compiled kernel, not counting the
    prewarm's own files); None if unreadable."""
    if cache_dir is None:
        return None
    try:
        return sum(1 for p in cache_dir.iterdir() if not p.name.startswith("grad-prewarm")) if cache_dir.is_dir() else 0
    except OSError:
        return None


def lock_path(cache_dir: Path, marker: str) -> Path:
    """The lock a prewarm holds while it warms one kernel set (one marker) into the cache."""
    return cache_dir / f"{marker.removesuffix('.done')}.lock"


def warming(cache_dir: Path | None) -> bool:
    """Whether a prewarm (this worker's or another's on a shared cache) is writing to the cache."""
    if cache_dir is None:
        return False
    try:
        paths = list(cache_dir.glob("grad-prewarm-*.lock"))
    except OSError:
        return False
    for path in paths:
        try:
            with path.open("rb") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    return True
                fcntl.flock(handle, fcntl.LOCK_UN)
        except OSError:  # removed since the glob, unreadable, or a filesystem without flock
            continue
    return False


def marker_name(gpu_name: str, versions: Mapping[str, str | None] | None = None) -> str:
    """The marker a finished warm-up leaves in the cache: it names everything the compiled
    kernels depend on, so a new image, GPU model or shape list warms again."""
    if versions is None:
        versions = {name: _version(name) for name in _PACKAGES}
    key = json.dumps(
        {"version": VERSION, "gpu": gpu_name, "packages": dict(versions), "passes": passes(),
         "causal_conv1d": importlib.util.find_spec("causal_conv1d") is not None},
        sort_keys=True,
    )
    return f"grad-prewarm-{hashlib.sha256(key.encode()).hexdigest()[:16]}.done"


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def needed(gpu_name: str, env: Mapping[str, str] | None = None) -> bool:
    """Whether this worker should warm up: fla-core is installed (the GPU image) and the cache
    has no marker for this image and GPU."""
    if _version("fla-core") is None:
        return False
    cache_dir = triton_cache_dir(env)
    return cache_dir is not None and not (cache_dir / marker_name(gpu_name)).exists()


def warm(device: Any, runs: Sequence[Run] | None = None, *, hidden: int = 256) -> None:
    """Runs a two-layer Qwen3.5 text model (transformers' code, random weights: one Gated DeltaNet
    layer, one attention layer) forward and backward as training does (bf16, right-padded rows),
    for each run of ``runs`` (default: ``passes()``)."""
    import torch
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    from .backends import torch_common as tc

    dtype = tc.pick_dtype(device)
    fused = dtype == torch.bfloat16 and tc.native_cuda_bf16(device)
    models: dict[Shape, Any] = {}
    for shape, rows, tokens, use_cache in passes() if runs is None else runs:
        if shape not in models:
            key_heads, value_heads, key_dim, value_dim = shape
            config = Qwen3_5TextConfig(
                vocab_size=64,
                hidden_size=hidden,
                intermediate_size=hidden,
                num_hidden_layers=2,
                layer_types=["linear_attention", "full_attention"],  # a cache needs an attention layer
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=64,
                linear_num_key_heads=key_heads,
                linear_num_value_heads=value_heads,
                linear_key_head_dim=key_dim,
                linear_value_head_dim=value_dim,
            )
            model = Qwen3_5TextModel(config).to(device=device, dtype=dtype).train()
            if fused:
                from .backends import qwen_kernels

                qwen_kernels.install(model.requires_grad_(False))
            models[shape] = model
        embeds = torch.randn(rows, tokens, hidden, device=device, dtype=dtype, requires_grad=True)
        mask = torch.ones(rows, tokens, device=device, dtype=torch.long)
        mask[1:, tokens // 2 :] = 0  # right padding, as collate_packed pads rows
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=fused):
            out = models[shape](inputs_embeds=embeds, attention_mask=mask, use_cache=use_cache)
        out.last_hidden_state.float().square().mean().backward()
        del embeds, mask, out
    if fused:
        # One frozen output chunk at the catalog's Qwen3.5 vocabulary
        # warms both halves of fused cross-entropy, including the VJP.
        head = torch.nn.Linear(hidden, 248320, bias=False, device=device, dtype=dtype).requires_grad_(False)
        rows = tc._ce_rows(head, None)
        h = torch.randn(rows, hidden, device=device, dtype=dtype, requires_grad=True)
        targets = torch.arange(rows, device=device)
        with tc.autocast(device):
            loss, _ = tc.chunked_cross_entropy(head, h, targets)
        loss.sum().backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main() -> int:
    """``python -m grad_trainer.prewarm GPU_NAME [DEVICE]``: warm the kernels on DEVICE (the
    worker's, e.g. ``cuda:1``; default ``cuda``), then write the marker."""
    logs.install()
    gpu_name = sys.argv[1] if len(sys.argv) > 1 else ""
    target = sys.argv[2] if len(sys.argv) > 2 else "cuda"
    cache_dir = triton_cache_dir()
    if cache_dir is None:
        return 0
    raw_ppid = os.environ.get("GRAD_PREWARM_PARENT_PID", "").strip()
    if not _bind_parent_death_signal(int(raw_ppid) if raw_ppid.isdigit() else None):
        return 0  # the worker died before this started
    cache_dir.mkdir(parents=True, exist_ok=True)
    marker = cache_dir / marker_name(gpu_name)
    with _exclusive(lock_path(cache_dir, marker.name)):
        # Workers sharing a cache (one node's model-cache volume) take turns: the first warms
        # it, the rest find its marker and exit. A held lock also tells a job's status that
        # new cache entries may not be its own (see ``warming``).
        if marker.exists():
            return 0
        return _warm_into(cache_dir, marker, target)


def _bind_parent_death_signal(parent_pid: int | None) -> bool:
    from ._vllm_worker import _bind_parent_death_signal as bind

    return bind(parent_pid)


@contextlib.contextmanager
def _exclusive(path: Path) -> Any:
    """Holds ``path`` locked; without the lock on a filesystem that has no flock (some FUSE and
    NFS mounts), where workers sharing the cache may then warm it side by side."""
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX)
        except OSError as exc:
            logs.log("warn", f"GPU kernel prewarm runs without its cache lock ({exc})")
        yield


def _child_path() -> list[str]:
    """Where the child finds what ``-I`` hides from it, all of it configured, none of it guessed:
    the directories the worker imports torch, triton, fla and transformers from, then its
    PYTHONPATH and user site-packages (when the worker uses them). Never the worker's
    script directory or current directory, unless one of those packages lives there."""
    # The kernel packages' own directories first: they are where the worker's imports resolved,
    # so the child gets the same builds whatever order the configured paths come in.
    paths: list[str] = []
    for name in _MODULES:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            continue
        locations = list(spec.submodule_search_locations or []) if spec is not None else []
        if locations:
            paths.append(os.path.dirname(os.path.abspath(locations[0])))
    if not sys.flags.ignore_environment:
        paths += [os.path.abspath(p) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if site.ENABLE_USER_SITE:
        paths.append(site.getusersitepackages())
    return list(dict.fromkeys(p for p in paths if isinstance(p, str) and p))


def _warm_into(cache_dir: Path, marker: Path, target: str) -> int:
    started = time.monotonic()
    import torch

    if not torch.cuda.is_available() or torch.version.cuda is None:
        return 0
    before = cache_entries(cache_dir) or 0
    try:
        device = torch.device(target)
        if device.index is not None:
            torch.cuda.set_device(device)
        warm(device)
    except Exception:
        logs.log("warn", "GPU kernel prewarm failed; the first training step compiles them instead", exc=True)
        return 1
    marker.write_text(_now_iso())
    logs.log(
        "info",
        f"prewarmed GPU kernels in {time.monotonic() - started:.0f} s",
        duration_s=round(time.monotonic() - started, 1),
        compiled=(cache_entries(cache_dir) or 0) - before,
    )
    return 0


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Prewarm:
    """The background warm-up subprocess of an idle worker."""

    def __init__(self, process: subprocess.Popen[bytes]) -> None:
        self.process = process

    @classmethod
    def start(
        cls, gpu_name: str, env: Mapping[str, str] | None = None, *,
        device: str | None = None, compute_fd: int | None = None,
    ) -> "Prewarm | None":
        """Starts the warm-up on ``device`` (the worker's CUDA target) if this worker needs one
        (see ``needed``)."""
        if not needed(gpu_name, env):
            return None
        child_env = {
            k: v for k, v in (os.environ if env is None else env).items() if not any(s in k.upper() for s in _SECRET_ENV)
        }
        child_env["GRAD_PREWARM_PARENT_PID"] = str(os.getpid())
        package_root = str(Path(__file__).resolve().parents[1])
        process = subprocess.Popen(
            [
                sys.executable,
                *("-I", "-B", "-c", _ENTRY_POINT, package_root, json.dumps(_child_path())),
                gpu_name,
                *([device] if device else []),
            ],
            env=child_env,
            stdin=subprocess.DEVNULL,
            # Keep the shared GPU reserved even if the driver delays exit after SIGKILL.
            pass_fds=() if compute_fd is None else (compute_fd,),
            start_new_session=True,  # a terminal's Ctrl-C reaches the worker, which stops it
        )
        logs.log("info", "prewarming GPU kernels in the background", pid=process.pid)
        return cls(process)

    def alive(self) -> bool:
        return self.process.poll() is None

    def stop(self) -> bool:
        """Stops a warm-up still running (a job needs the GPU, or the worker is exiting); True if
        it was still running. Never waits more than twice ``_STOP_WAIT_S``: a process stuck in
        the GPU driver may not die at once, and the job goes on regardless."""
        if self.process.poll() is not None:
            return False
        self.process.terminate()
        try:
            self.process.wait(_STOP_WAIT_S)
        except subprocess.TimeoutExpired:
            self.process.kill()
            try:
                self.process.wait(_STOP_WAIT_S)
            except subprocess.TimeoutExpired:
                logs.log("warn", "the GPU kernel prewarm did not exit after SIGKILL; going on without it", pid=self.process.pid)
                return True
        logs.log("info", "stopped the GPU kernel prewarm; a job compiles whatever it had not")
        return True


if __name__ == "__main__":
    sys.exit(main())
