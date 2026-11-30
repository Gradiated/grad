"""Security-hardened tar.gz validation, extraction, and archiving utilities.

Protects against Zip-Slip / Tar-Slip path traversal, escaping symlinks/hardlinks,
special device/FIFO nodes, and decompression bombs.
"""

from __future__ import annotations

import io
import os
import posixpath
import tarfile
from pathlib import Path

from .models import InvalidArchiveError

DEFAULT_MAX_ARCHIVE_BYTES = 512 * 1024 * 1024  # 512 MiB uncompressed ceiling
DEFAULT_MAX_ARCHIVE_FILES = 50_000


def _normalize_member_path(name: str) -> str:
    if "\x00" in name:
        raise InvalidArchiveError("Archive member path contains NUL byte")
    if "\\" in name:
        raise InvalidArchiveError(f"Archive member path contains backslash: {name!r}")
    if name.startswith("/"):
        raise InvalidArchiveError(f"Archive member path must be relative, got {name!r}")
    # Strip leading "./" segments safely without allowing ".."
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise InvalidArchiveError(f"Archive member path escapes destination: {name!r}")
    return "/".join(parts)


def _check_link_target(member_rel: str, linkname: str, *, is_hardlink: bool) -> None:
    if "\x00" in linkname or "\\" in linkname:
        raise InvalidArchiveError(f"Link target contains invalid characters: {linkname!r}")
    if linkname.startswith("/"):
        raise InvalidArchiveError(
            f"Link target must not be absolute (escapes destination): {linkname!r}"
        )
    if is_hardlink:
        resolved = posixpath.normpath(linkname)
    else:
        parent = posixpath.dirname(member_rel)
        joined = posixpath.join(parent, linkname) if parent else linkname
        resolved = posixpath.normpath(joined)
    if resolved == ".." or resolved.startswith("../") or resolved.startswith("/"):
        raise InvalidArchiveError(
            f"Link {member_rel!r} -> {linkname!r} escapes archive destination"
        )


def validate_tar_gz(
    tar_gz_bytes: bytes,
    *,
    max_uncompressed_bytes: int = DEFAULT_MAX_ARCHIVE_BYTES,
    max_files: int = DEFAULT_MAX_ARCHIVE_FILES,
) -> bytes:
    """Validate a tar.gz payload and return normalized, safe uncompressed tar bytes.

    Rejects:
    - Corrupt / non-tar.gz input
    - Absolute paths or ``..`` traversal segments
    - Symlinks or hardlinks targeting absolute paths or escaping the archive root
    - Character/block devices and FIFOs
    - Excessive file counts or uncompressed sizes
    """
    if not tar_gz_bytes:
        raise InvalidArchiveError("Archive body is empty")

    try:
        src_buf = io.BytesIO(tar_gz_bytes)
        with tarfile.open(fileobj=src_buf, mode="r:*") as tf:
            members = tf.getmembers()
            if len(members) > max_files:
                raise InvalidArchiveError(
                    f"Archive contains {len(members)} entries, exceeding limit {max_files}"
                )

            out_buf = io.BytesIO()
            total_bytes = 0
            symlink_paths: set[str] = set()
            with tarfile.open(fileobj=out_buf, mode="w") as out_tf:
                for member in members:
                    if member.isdev() or member.ischr() or member.isblk() or member.isfifo():
                        raise InvalidArchiveError(
                            f"Archive contains forbidden special file: {member.name!r}"
                        )

                    norm_name = _normalize_member_path(member.name)
                    if not norm_name:
                        # Skip root '.' directory marker safely
                        continue

                    # Reject extracting any path whose parent directory is an earlier symlink.
                    parent = posixpath.dirname(norm_name)
                    while parent:
                        if parent in symlink_paths:
                            raise InvalidArchiveError(
                                f"Archive member {norm_name!r} traverses through symlink {parent!r}"
                            )
                        parent = posixpath.dirname(parent)

                    if member.issym():
                        _check_link_target(norm_name, member.linkname, is_hardlink=False)
                        symlink_paths.add(norm_name)
                    elif member.islnk():
                        _check_link_target(norm_name, member.linkname, is_hardlink=True)
                    elif not (member.isfile() or member.isdir()):
                        raise InvalidArchiveError(
                            f"Unsupported tar entry type for {member.name!r}"
                        )

                    total_bytes += max(0, member.size)
                    if total_bytes > max_uncompressed_bytes:
                        raise InvalidArchiveError(
                            f"Archive uncompressed size exceeds limit ({max_uncompressed_bytes} bytes)"
                        )

                    new_info = tarfile.TarInfo(name=norm_name)
                    new_info.type = member.type
                    new_info.size = member.size if member.isfile() else 0
                    new_info.mode = member.mode & 0o7777
                    new_info.mtime = member.mtime
                    if member.issym() or member.islnk():
                        new_info.linkname = member.linkname

                    if member.isfile():
                        extracted = tf.extractfile(member)
                        if extracted is None:
                            raise InvalidArchiveError(f"Could not read file entry {member.name!r}")
                        data = extracted.read(max_uncompressed_bytes + 1)
                        if len(data) != member.size:
                            new_info.size = len(data)
                        out_tf.addfile(new_info, io.BytesIO(data))
                    else:
                        out_tf.addfile(new_info)

            return out_buf.getvalue()
    except InvalidArchiveError:
        raise
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise InvalidArchiveError(f"Invalid tar.gz archive: {exc}") from exc


def safe_extract_tar_gz(
    tar_gz_bytes: bytes,
    dest_dir: Path,
    *,
    max_uncompressed_bytes: int = DEFAULT_MAX_ARCHIVE_BYTES,
    max_files: int = DEFAULT_MAX_ARCHIVE_FILES,
) -> int:
    """Validate and safely extract a tar.gz payload into ``dest_dir``."""
    safe_tar = validate_tar_gz(
        tar_gz_bytes,
        max_uncompressed_bytes=max_uncompressed_bytes,
        max_files=max_files,
    )
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    count = 0

    with tarfile.open(fileobj=io.BytesIO(safe_tar), mode="r:") as tf:
        for member in tf.getmembers():
            target = (dest_root / member.name).resolve()
            if target != dest_root and dest_root not in target.parents:
                raise InvalidArchiveError(
                    f"Extracted path {member.name!r} escapes destination {dest_root}"
                )
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                assert src is not None
                with open(target, "wb") as f:
                    f.write(src.read())
                os.chmod(target, member.mode & 0o7777 or 0o644)
                count += 1
            elif member.issym():
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink():
                    target.unlink()
                os.symlink(member.linkname, target)
                count += 1
            elif member.islnk():
                link_target = (dest_root / member.linkname).resolve()
                if link_target != dest_root and dest_root not in link_target.parents:
                    raise InvalidArchiveError(
                        f"Hardlink target {member.linkname!r} escapes destination"
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink():
                    target.unlink()
                os.link(link_target, target)
                count += 1

    return count


def create_tar_gz_from_dir(src_dir: Path) -> bytes:
    """Pack a directory or file into tar.gz bytes."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        if src_dir.is_file():
            tf.add(src_dir, arcname=src_dir.name)
        else:
            for item in sorted(src_dir.iterdir()):
                tf.add(item, arcname=item.name)
    return buf.getvalue()


def single_file_tar(filename: str, data: bytes, mode: int = 0o644) -> bytes:
    """Build an uncompressed tar stream containing a single file."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        info = tarfile.TarInfo(name=filename)
        info.size = len(data)
        info.mode = mode
        tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()
