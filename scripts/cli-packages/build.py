"""Repackage the four stable Grad release archives without rebuilding any binary."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "https://github.com/Gradiated/grad"
DESCRIPTION = "Grad CLI and local server for training, evaluating and serving models"
# Linux releases are static musl builds. macOS minimums match the CLI and server.
TARGETS = {
    "x86_64-unknown-linux-musl": ("linux", "x64", "manylinux_2_17_x86_64.musllinux_1_2_x86_64"),
    "aarch64-unknown-linux-musl": ("linux", "arm64", "manylinux_2_17_aarch64.musllinux_1_2_aarch64"),
    "x86_64-apple-darwin": ("darwin", "x64", "macosx_10_12_x86_64"),
    "aarch64-apple-darwin": ("darwin", "arm64", "macosx_11_0_arm64"),
}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def unpack(archive, directory, target):
    expected, name = archive.with_name(archive.name + ".sha256").read_text().split()
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if name != archive.name or digest != expected:
        raise ValueError(f"Bad checksum for {archive.name}")

    files = ["grad", "grad-server", "LICENSE"]
    if target == "aarch64-apple-darwin":
        files.extend(["grad-mlx", "mlx.metallib"])
    directory.mkdir(parents=True)
    with tarfile.open(archive, "r:gz") as bundle:
        for name in files:
            member = bundle.getmember(f"grad-{target}/{name}")
            if not member.isfile() or not member.size:
                raise ValueError(f"Invalid release member: {member.name}")
            path = directory / name
            with bundle.extractfile(member) as src, path.open("wb") as dest:
                shutil.copyfileobj(src, dest)
            path.chmod(0o755 if name.startswith("grad") else 0o644)
    return digest


def npm_manifest(directory, version, name, **options):
    write_json(directory / "package.json", {
        "name": name, "version": version, "description": DESCRIPTION,
        "license": "MIT", "repository": f"git+{REPO}.git",
        "publishConfig": {"access": "public"}, **options,
    })


def wheel(directory, version, platform, source):
    with tempfile.TemporaryDirectory() as tmp:
        package = Path(tmp) / "grad_cli"
        shutil.copytree(source, package)
        shutil.copyfile(HERE / "grad_cli.py", package / "__init__.py")
        info = Path(tmp) / f"grad_cli-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.3\nName: grad-cli\nVersion: {version}\n"
            f"Summary: {DESCRIPTION}\nHome-page: {REPO}\nLicense: MIT\n"
            "Requires-Python: >=3.9\nDescription-Content-Type: text/markdown\n\n"
            f"{DESCRIPTION}. [Quickstart]({REPO}#quickstart)\n"
        )
        (info / "entry_points.txt").write_text("[console_scripts]\ngrad = grad_cli:main\ngrad-cli = grad_cli:main\n")
        tags = "".join(f"Tag: py3-none-{tag}\n" for tag in platform.split("."))
        (info / "WHEEL").write_text(
            "Wheel-Version: 1.0\nGenerator: grad\nRoot-Is-Purelib: false\n" + tags
        )
        subprocess.run([sys.executable, "-m", "wheel", "pack", tmp, "-d", directory], check=True)


def build(version, archives, output):
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("Expected a stable version")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use an empty output directory")
    assets = {}
    packages = {}
    wheels = output / "wheels"
    wheels.mkdir()
    for target, (os, cpu, platform) in TARGETS.items():
        archive = archives / f"grad-{target}.tar.gz"
        native = output / "npm" / f"cli-{os}-{cpu}"
        digest = unpack(archive, native, target)
        system = f"{target.split('-')[0]}-{os}"
        assets[system] = {"name": archive.name, "sha256": digest}
        wheel(wheels, version, platform, native)
        name = f"@gradiated/{native.name}"
        packages[name] = version
        npm_manifest(native, version, name, os=[os], cpu=[cpu])

    cli = output / "npm/cli"
    cli.mkdir()
    shutil.copyfile(HERE.parents[1] / "LICENSE", cli / "LICENSE")
    shutil.copyfile(HERE / "grad.cjs", cli / "grad.cjs")
    (cli / "grad.cjs").chmod(0o755)
    npm_manifest(cli, version, "@gradiated/cli", bin={"grad": "grad.cjs"}, optionalDependencies=packages)
    shutil.copytree(HERE / "nix", output / "nix")
    write_json(output / "nix/release.json", {"version": version, "assets": assets})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.version, args.archives, args.output)
