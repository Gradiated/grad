"""Embedded CLI bootstrap. No imports from the user's working directory."""

import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile


def source(version):
    if override := os.environ.get("GRAD_DIRECT_SOURCE"):
        return Path(override).resolve(strict=True)
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    root = data / "gradiated" / "runtime" / version
    if not root.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            repo = Path(tmp) / "grad"
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--quiet",
                    "--depth=1",
                    "--branch",
                    f"v{version}",
                    "https://github.com/Gradiated/grad.git",
                    repo,
                ],
                check=True,
                stdin=subprocess.DEVNULL,
            )
            if not root.exists():
                repo.rename(root)
    return root


def launch():
    _, version, action, mode = sys.argv
    root = source(version)
    trainer = root / "server/trainer"
    if action == "train":
        api = root / "server/api"
        if not (api / "node_modules/tsx").exists():
            subprocess.run(
                ["pnpm", "install", "--frozen-lockfile", "--ignore-scripts", "--prod=false"],
                cwd=api,
                stdin=subprocess.DEVNULL,
                check=True,
                stdout=sys.stderr,
            )
    os.environ.setdefault("GRAD_DEV_MODELS", "1")
    python = [
        "python",
        "-I",
        "-c",
        "import sys; sys.path.insert(0,sys.argv[1]); from grad_trainer.direct import main; main()",
        str(trainer),
    ]
    device = os.environ.get("GRAD_TRAINER_DEVICE") or "auto"
    custom = os.environ.get("GRAD_TRAINER_PYTHON")
    backend = device.partition(":")[0]
    if backend == "auto" and not custom:
        if sys.platform == "darwin" and platform.machine() == "arm64":
            backend = "mps"
        elif shutil.which("nvidia-smi"):
            backend = "cuda"
        elif Path("/dev/kfd").exists():
            backend = "rocm"
        else:
            device = backend = "cpu"
    os.environ["GRAD_TRAINER_DEVICE"] = device
    if custom or (mode == "preview" and device == "cpu"):
        cmd = [sys.executable, *python[1:]]
    else:
        lock = {"mps": "mps", "rocm": "rocm", "cuda": "gpu"}.get(backend, "cpu")
        cmd = [
            "uv",
            "run",
            "--no-config",
            "--no-project",
            "--python",
            "3.12" if lock in ("gpu", "rocm") else "3.13",
            "--with-requirements",
            str(trainer / f"requirements-{lock}.lock"),
            *python,
        ]
    # Preserve stdin for the actual runtime and let it finish graceful worker hand-back on SIGINT.
    os.execvp(cmd[0], cmd)


try:
    sys.exit(launch())
except (OSError, subprocess.CalledProcessError) as error:
    sys.exit(f"Cannot prepare Grad runtime: {error}")
