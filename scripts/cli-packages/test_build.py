"""Exercise the release layout with tiny archives and no network."""

import hashlib
import io
import json
import subprocess
import tarfile
import tempfile
import unittest
import zipfile
from os import environ
from pathlib import Path

from build import TARGETS, build
from release import assemble

VERSION = "1.2.3"


class Packages(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "dist"
        for target in TARGETS:
            archive = self.root / f"grad-{target}.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                for name in ("grad", "grad-server", "LICENSE", "grad-mlx", "mlx.metallib", "extra"):
                    member = tarfile.TarInfo(f"grad-{target}/{name}")
                    data = f'#!/bin/sh\necho "{target} $1"\n'.encode()
                    member.size = len(data)
                    tar.addfile(member, io.BytesIO(data))
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            (self.root / (archive.name + ".sha256")).write_text(f"{digest}  {archive.name}\n")

    def test_packages(self):
        build(VERSION, self.root, self.out)
        manifest = json.loads((self.out / "nix/release.json").read_text())
        self.assertEqual(len(manifest["assets"]), 4)
        npm = self.out / "npm"
        deps = json.loads((npm / "cli/package.json").read_text())["optionalDependencies"]
        self.assertEqual(len(deps), 4)
        for target, (os, cpu, platform) in TARGETS.items():
            system = f"{target.split('-')[0]}-{os}"
            self.assertEqual(manifest["assets"][system]["name"], f"grad-{target}.tar.gz")
            native = npm / f"cli-{os}-{cpu}"
            self.assertEqual(deps["@gradiated/" + native.name], VERSION)
            files = {"grad", "grad-server", "LICENSE"}
            if system == "aarch64-darwin":
                files.update(["grad-mlx", "mlx.metallib"])
            self.assertEqual({p.name for p in native.iterdir()}, files | {"package.json"})
            with zipfile.ZipFile(self.out / f"wheels/grad_cli-{VERSION}-py3-none-{platform}.whl") as wheel:
                for name in files:
                    self.assertEqual(wheel.read("grad_cli/" + name), (native / name).read_bytes())
                self.assertTrue(wheel.getinfo("grad_cli/grad").external_attr >> 16 & 0o111)
        modules = npm / "cli/node_modules/@gradiated"
        modules.mkdir(parents=True)
        platform = subprocess.check_output(["node", "-p", "process.platform + '-' + process.arch"], text=True).strip()
        (modules / f"cli-{platform}").symlink_to(npm / f"cli-{platform}")
        launcher = self.root / "grad"
        launcher.symlink_to(npm / "cli/grad.sh")
        result = subprocess.check_output([launcher, "a b"], text=True)
        target = next(key for key, (os, cpu, _) in TARGETS.items() if f"{os}-{cpu}" == platform)
        self.assertEqual(result, f"{target} a b\n")

        # User Node defaults and preload output must not affect Grad's executable or stdout.
        (self.root / "preload.cjs").write_text('console.log("startup")\n')
        for options in ("--input-type=module", "--require=./preload.cjs"):
            with self.subTest(node_options=options):
                run = subprocess.run(
                    [launcher, "a b"], cwd=self.root, text=True, capture_output=True,
                    env={**environ, "NODE_OPTIONS": options},
                )
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(run.stdout, result)

        # A supervisor must be able to signal the native process by the PID it launched.
        (modules / f"cli-{platform}/grad").write_text("#!/bin/sh\necho $$\n")
        with subprocess.Popen([launcher], stdout=subprocess.PIPE, text=True) as proc:
            pid, _ = proc.communicate(timeout=10)
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(int(pid), proc.pid)

    def test_release_links_are_pinned_to_the_same_version(self):
        build(VERSION, self.root, self.out)
        tarballs = self.out / "tarballs"
        tarballs.mkdir()
        for native in (self.out / "npm").glob("cli-*"):
            subprocess.run(["npm", "pack", "--ignore-scripts", "--silent", "--pack-destination", tarballs, native], check=True)
        assemble(self.out)
        url = f"https://github.com/Gradiated/grad/releases/download/v{VERSION}"
        index = (self.out / "github/grad-cli.html").read_text()
        for wheel in (self.out / "wheels").glob("*.whl"):
            digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
            self.assertIn(f"{url}/{wheel.name}#sha256={digest}", index)
        with tarfile.open(self.out / "github/grad-cli.tgz") as tgz:
            launcher = json.load(tgz.extractfile("package/package.json"))
            self.assertEqual(set(launcher["optionalDependencies"].values()),
                             {f"{url}/{path.name}" for path in tarballs.glob("*.tgz")})

    def test_refuse_corrupt_archive(self):
        (self.root / f"grad-{next(iter(TARGETS))}.tar.gz").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Bad checksum"):
            build(VERSION, self.root, self.out)

    def test_refuse_prerelease(self):
        with self.assertRaisesRegex(ValueError, "stable version"):
            build("1.2.3-rc.1", self.root, self.out)


if __name__ == "__main__":
    unittest.main()
