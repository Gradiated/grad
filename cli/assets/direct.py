"""Embedded CLI bootstrap. No imports from the user's working directory."""

import json
import os
from pathlib import Path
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
            )
            if not root.exists():
                repo.rename(root)
    return root


def launch():
    args = json.load(sys.stdin)
    root = source(sys.argv[1])
    trainer = root / "server/trainer"
    if args["action"] == "train":
        api = root / "server/api"
        if not (api / "node_modules/tsx").exists():
            subprocess.run(
                ["pnpm", "install", "--frozen-lockfile", "--ignore-scripts", "--prod=false"],
                cwd=api,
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
    dataset = args.get("request", {}).get("dataset", "")
    if os.environ.get("GRAD_TRAINER_PYTHON") or (args.get("plan") and not dataset.startswith("hf://")):
        cmd = [sys.executable, *python[1:]]
    else:
        device = os.environ.get("GRAD_TRAINER_DEVICE") or ("cuda" if shutil.which("nvidia-smi") else "cpu")
        lock = "gpu" if device.startswith("cuda") else "cpu"
        cmd = [
            "uv",
            "run",
            "--no-config",
            "--no-project",
            "--python",
            "3.12" if lock == "gpu" else "3.13",
            "--with-requirements",
            str(trainer / f"requirements-{lock}.lock"),
            *python,
        ]
    return subprocess.run(cmd, input=json.dumps(args), text=True).returncode


try:
    sys.exit(launch())
except (OSError, subprocess.CalledProcessError) as error:
    sys.exit(f"Cannot prepare Grad runtime: {error}")
