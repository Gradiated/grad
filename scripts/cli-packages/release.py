"""Make the same packages installable directly from a GitHub Release."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def assemble(packages):
    release = packages / "github"
    release.mkdir()
    manifest = json.loads((packages / "npm/cli/package.json").read_text())
    url = f"https://github.com/Gradiated/grad/releases/download/v{manifest['version']}"
    links = []
    for path in sorted((packages / "wheels").glob("*.whl")):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        links.append(f'<a href="{url}/{path.name}#sha256={digest}">{path.name}</a>')
    (release / "grad-cli.html").write_text("<!doctype html>\n" + "\n".join(links) + "\n")

    # Direct installs resolve platform tarballs from the same versioned release.
    for name in manifest["optionalDependencies"]:
        tarball = f"{name.replace('@', '').replace('/', '-')}-{manifest['version']}.tgz"
        if not (packages / "tarballs" / tarball).is_file():
            raise FileNotFoundError(tarball)
        manifest["optionalDependencies"][name] = f"{url}/{tarball}"
    with tempfile.TemporaryDirectory() as tmp:
        cli = Path(tmp) / "cli"
        shutil.copytree(packages / "npm/cli", cli)
        (cli / "package.json").write_text(json.dumps(manifest, indent=2) + "\n")
        filename = subprocess.check_output(["npm", "pack", "--ignore-scripts", "--silent"], cwd=cli, text=True)
        shutil.copyfile(cli / filename.strip(), release / "grad-cli.tgz")


if __name__ == "__main__":
    assemble(Path(sys.argv[1]))
