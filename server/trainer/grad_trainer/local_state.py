"""One recoverable optimizer checkpoint per unfinished direct run."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import os
import sys
import tempfile
import json
from pathlib import Path
import re
import shutil

from .local_data import snapshot_digest
from .runner_types import ResumeState


@contextmanager
def run_lock(directory: Path, *, resume: bool = False):
    """Resumes only read the source. Writers need a writable descriptor on NFS."""
    path = directory / ".run.lock"
    # Older runs predate locks. Leave validation of their plan, inputs and
    # checkpoint to LocalRun.create without modifying the source directory.
    if resume and not path.exists():
        yield
        return
    with path.open("rb" if resume else "ab") as lock:
        try:
            mode = fcntl.LOCK_SH if resume else fcntl.LOCK_EX
            fcntl.flock(lock, mode | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("This run is still in use. Stop the active trainer before resuming.") from error
        yield


def _fingerprint(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _backup(directory: Path, checkpoint: Path, destination: Path, step: int) -> None:
    """Publish only complete recovery state. Leave the input and full plan on this device."""
    from .bundles import bundle_directory

    plan = json.loads((directory / "plan.json").read_text())
    config = plan["resolved_config"]
    header = {
        "engine": plan.get("engine", "torch"),
        "resolved_config": {"rule_version": config["rule_version"]},
        "config_sha256": _fingerprint(config),
    }
    # The checkpoint writer is serialized. Link into a private tree on the
    # run filesystem, then atomically publish a complete archive in the outbox.
    with tempfile.TemporaryDirectory(dir=directory) as work, tempfile.TemporaryDirectory(dir=destination) as spool:
        root = Path(work)
        (root / "plan.json").write_text(json.dumps(header))
        (root / "records.sha256").write_text((directory / "records.sha256").read_text())
        (root / "latest").write_text(str(step))

        def link_or_copy(src, dst):
            try:
                os.link(src, dst)
            except OSError:
                shutil.copyfile(src, dst)

        shutil.copytree(checkpoint / "trainer_state", root / f"checkpoint-{step}" / "trainer_state",
                        copy_function=link_or_copy, symlinks=True)
        bundle = bundle_directory(root, Path(spool) / "pending", manifest={"kind": "recovery", "step": step},
                                  validate=False)
        published = destination / f"{step}-{bundle.sha256}.recovery"
        bundle.path.replace(published)
        # Keep the same rolling window as server-side recovery. Publish
        # first so an interrupted save cannot discard the last good copy.
        pending = []
        for path in destination.glob("*.recovery"):
            match = re.fullmatch(r"([0-9]+)-[a-f0-9]{64}\.recovery", path.name)
            if match and path != published:
                pending.append((int(match[1]), path))
        keep = {step}
        for previous, path in sorted(pending, reverse=True):
            if previous in keep or len(keep) == 3:
                path.unlink(missing_ok=True)
            else:
                keep.add(previous)


@dataclass
class LocalRun:
    directory: Path
    resume: ResumeState | None
    latest: Path | None = None
    backup: Path | None = None
    backup_failed: bool = False

    @classmethod
    def create(
        cls, directory: Path, plan: dict, records: Path, previous: str | None, *, snapshot_receipt: Path | None = None
    ) -> LocalRun:
        # Hash the actual ordered input. Equal row counts and a matching recipe
        # are insufficient when a dataset has been edited in place.
        digest = snapshot_digest(records)
        resume = None
        if previous:
            prior = Path(previous)
            if (prior / "artifact.grad.tar.gz").exists():
                raise ValueError("This run has already finished.")
            saved = json.loads((prior / "plan.json").read_text())
            if saved.get("engine", "torch") != plan.get("engine", "torch"):
                raise ValueError("Resume requires the original training engine.")
            before, after = saved["resolved_config"], plan["resolved_config"]
            changed = sorted(key for key in before.keys() | after.keys()
                             if key not in before or key not in after or before[key] != after[key])
            if "config_sha256" in saved:
                changed = [] if _fingerprint(after) == saved["config_sha256"] else ["configuration fingerprint"]
            try:
                records_status = "changed" if (prior / "records.sha256").read_text() != digest else None
            except (OSError, UnicodeDecodeError):
                records_status = "unverifiable"
            if changed or records_status:
                details = []
                if changed:
                    details.append(f"Changed resolved settings: {', '.join(changed)}.")
                if records_status == "changed":
                    details.append("Training records changed (content or order).")
                elif records_status:
                    details.append("The original run has no readable records hash to check the training records against.")
                raise ValueError("Resume requires the original training configuration and records. " + " ".join(details))
            try:
                suffix = (prior / "latest").read_text().strip()
            except FileNotFoundError as error:
                raise ValueError("This run has no complete checkpoint yet.") from error
            # A second save at the same step carries a generation suffix.
            match = re.fullmatch(r"([1-9][0-9]*)(?:-[0-9]+)?", suffix)
            if not match:
                raise ValueError("Missing or invalid local checkpoint.")
            resume = ResumeState(int(match[1]), prior / f"checkpoint-{suffix}")
            if not resume.checkpoint_dir.is_dir():
                raise ValueError("Missing or invalid local checkpoint.")
        directory.mkdir(mode=0o700, parents=True)
        # The CLI reads plan.json before resuming. Publish the lock file first
        # so a new run is never mistaken for a lockless archive.
        (directory / ".run.lock").touch()
        (directory / "plan.json").write_text(json.dumps(plan, indent=2))
        (directory / "records.sha256").write_text(digest)
        if snapshot_receipt is not None:
            # Delivery may outlive the launcher and the training volume.
            # Only the digest belongs in the outbox, never training data.
            try:
                # A fixed name lets the CLI clean up after a hard stop.
                staged = snapshot_receipt.with_name(snapshot_receipt.name + ".tmp")
                with ExitStack() as cleanup:
                    with staged.open("x") as stream:
                        cleanup.callback(staged.unlink, missing_ok=True)
                        stream.write(digest)
                    staged.replace(snapshot_receipt)
            except OSError as exc:
                print(f"Could not journal dataset fingerprint: {exc}", file=sys.stderr)
        if resume:
            (directory / "resumed_from").write_text(str(resume.checkpoint_dir.resolve()))
        return cls(directory, resume)

    @property
    def retry_from(self) -> ResumeState | None:
        """This run's newest checkpoint, or the one it started from when it has saved none."""
        if self.latest is None:
            return self.resume
        return ResumeState(int(self.latest.name.split("-")[1]), self.latest)

    def save(self, step: int, _score: float | None, source: Path, _metadata: dict) -> None:
        # The runner writes under this directory and removes source after the
        # callback. Rename on the same filesystem and publish only complete state.
        suffix = str(step)
        generation = 0
        while (checkpoint := self.directory / f"checkpoint-{suffix}").exists():
            generation += 1
            suffix = f"{step}-{generation}"
        source.rename(checkpoint)
        pointer = self.directory / "latest.tmp"
        try:
            pointer.write_text(suffix)
            pointer.replace(self.directory / "latest")
        except OSError:
            shutil.rmtree(checkpoint, ignore_errors=True)
            raise
        if self.latest:
            shutil.rmtree(self.latest)
        self.latest = checkpoint
        if self.backup is not None:
            try:
                _backup(self.directory, checkpoint, self.backup, step)
                self.backup_failed = False
            except (OSError, ValueError, KeyError) as error:
                self.backup_failed = True
                print(f"Checkpoint {step} retained locally. Backup preparation failed: {error}", file=sys.stderr)

    def finish(self) -> None:
        if self.backup_failed:
            return
        # The canonical bundle is now durable. Free the optimizer and RNG state.
        (self.directory / "latest").unlink(missing_ok=True)
        if self.latest:
            shutil.rmtree(self.latest)
