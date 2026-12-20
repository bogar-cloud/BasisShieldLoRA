"""Versioned inventory of exact file bytes for a ShieldTorch bundle.

The manifest must come from a trusted source; comparing files to an unsigned
manifest does not authenticate it. Verification reads the listed files but
neither loads a model nor makes an application ready. Serve from a stable,
read-only bundle if files are consumed after validation.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import stat
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

SCHEMA_VERSION = 1
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_BUNDLE_FILES = 16384
_MAX_PATH_BYTES = 1024
_MAX_FILE_BYTES = (1 << 63) - 1
_CHUNK_BYTES = 1 << 20
_SHA256 = re.compile(r"[0-9a-f]{64}")
_ENTRY_FIELDS = frozenset({"path", "exact_byte_size", "sha256"})
_MANIFEST_FIELDS = frozenset({"schema_version", "files"})


class BundleManifestError(ValueError):
    """Invalid manifest syntax, schema or required-file inventory."""


class BundleIntegrityError(BundleManifestError):
    """An existing bundle member did not match its required metadata."""


def _member_name(value: object) -> str:
    if type(value) is not str or not value:
        raise BundleManifestError("bundle paths must be nonempty strings")
    if len(value) > _MAX_PATH_BYTES or not value.isprintable():
        raise BundleManifestError("bundle path is too long or contains nonprinting characters")
    if len(value.encode("utf-8")) > _MAX_PATH_BYTES:
        raise BundleManifestError("bundle path is too long")
    if "\\" in value or ":" in value or any(p in {"", ".", ".."} for p in value.split("/")):
        raise BundleManifestError("bundle paths must be canonical, relative POSIX paths")
    return value


def _required_names(paths: Iterable[str]) -> tuple[str, ...]:
    if isinstance(paths, (str, bytes, bytearray)):
        raise BundleManifestError("required_paths must be an iterable of paths")
    try:
        iter_paths = iter(paths)
    except TypeError as exc:
        raise BundleManifestError("required_paths must be an iterable of paths") from exc
    names: set[str] = set()
    for path in iter_paths:
        name = _member_name(path)
        if name in names:
            raise BundleManifestError(f"duplicate bundle path: {name!r}")
        names.add(name)
        if len(names) > MAX_BUNDLE_FILES:
            raise BundleManifestError("bundle has too many files")
    if not names:
        raise BundleManifestError("bundle file inventory must not be empty")
    return tuple(sorted(names))


def _object_from_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise BundleManifestError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _reject_json_constant(_: str) -> object:
    raise BundleManifestError("nonfinite JSON value in manifest")


@dataclass(frozen=True, slots=True)
class BundleEntry:
    """Metadata for one ordinary bundle file."""

    path: str
    exact_byte_size: int
    sha256: str

    def __post_init__(self) -> None:
        _member_name(self.path)
        if type(self.exact_byte_size) is not int or not 0 <= self.exact_byte_size <= _MAX_FILE_BYTES:
            raise BundleManifestError("exact_byte_size must be a nonnegative supported integer")
        if type(self.sha256) is not str or _SHA256.fullmatch(self.sha256) is None:
            raise BundleManifestError("sha256 must be 64 lowercase hexadecimal characters")


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _observation(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return (*_identity(info), info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _require_directory(info: os.stat_result, label: str) -> None:
    if not stat.S_ISDIR(info.st_mode):
        raise BundleIntegrityError(f"expected a real, non-symlink bundle directory: {label!r}")


def _require_regular(info: os.stat_result, label: str) -> None:
    if not stat.S_ISREG(info.st_mode):
        raise BundleIntegrityError(f"expected a regular, non-symlink bundle file: {label!r}")


# Keep directory traversal relative to open handles when the OS exposes openat.
_USE_DIRECTORY_FDS = (
    os.open in getattr(os, "supports_dir_fd", ())
    and os.stat in getattr(os, "supports_dir_fd", ())
    and hasattr(os, "O_NOFOLLOW")
    and hasattr(os, "O_DIRECTORY")
)
_FILE_FLAGS = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)


@contextmanager
def _open_root(root: Path) -> Iterator[int | None]:
    observed = root.lstat()
    _require_directory(observed, str(root))
    if not _USE_DIRECTORY_FDS:
        yield None
        return
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if _identity(os.fstat(fd)) != _identity(observed):
            raise BundleIntegrityError("bundle root changed while opening")
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _open_member(root: Path, root_fd: int | None, name: str) -> Iterator[BinaryIO]:
    parts = name.split("/")
    if root_fd is None:
        path = root
        for part in parts[:-1]:
            path /= part
            _require_directory(path.lstat(), name)
        path /= parts[-1]
        observed = path.lstat()
        _require_regular(observed, name)
        fd = os.open(path, _FILE_FLAGS | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb") as stream:
            if _identity(os.fstat(stream.fileno())) != _identity(observed):
                raise BundleIntegrityError(f"bundle member changed while opening: {name!r}")
            yield stream
        return

    directory = root_fd
    opened_dirs: list[int] = []
    try:
        for part in parts[:-1]:
            observed = os.stat(part, dir_fd=directory, follow_symlinks=False)
            _require_directory(observed, name)
            directory = os.open(
                part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory
            )
            opened_dirs.append(directory)
            if _identity(os.fstat(directory)) != _identity(observed):
                raise BundleIntegrityError(f"bundle directory changed while opening: {name!r}")
        observed = os.stat(parts[-1], dir_fd=directory, follow_symlinks=False)
        _require_regular(observed, name)
        fd = os.open(parts[-1], _FILE_FLAGS | os.O_NOFOLLOW, dir_fd=directory)
        with os.fdopen(fd, "rb") as stream:
            if _identity(os.fstat(stream.fileno())) != _identity(observed):
                raise BundleIntegrityError(f"bundle member changed while opening: {name!r}")
            yield stream
    finally:
        for fd in reversed(opened_dirs):
            os.close(fd)


def _measure(
    root: Path, root_fd: int | None, name: str, expected_size: int | None = None
) -> tuple[int, str]:
    with _open_member(root, root_fd, name) as stream:
        observed = os.fstat(stream.fileno())
        _require_regular(observed, name)
        if expected_size is not None and observed.st_size != expected_size:
            raise BundleIntegrityError(f"exact_byte_size mismatch for {name!r}")
        digest = hashlib.sha256()
        total = 0
        while chunk := stream.read(_CHUNK_BYTES):
            total += len(chunk)
            if total > observed.st_size:
                raise BundleIntegrityError(f"bundle member changed size while reading: {name!r}")
            digest.update(chunk)
        if total != observed.st_size or _observation(os.fstat(stream.fileno())) != _observation(observed):
            raise BundleIntegrityError(f"bundle member changed while reading: {name!r}")
    return total, digest.hexdigest()


@dataclass(frozen=True, slots=True)
class BundleManifest:
    """Immutable inventory, sorted by path and serialized as versioned JSON."""

    files: tuple[BundleEntry, ...]
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != SCHEMA_VERSION:
            raise BundleManifestError("unsupported schema_version")
        if type(self.files) not in (tuple, list):
            raise BundleManifestError("files must be a sequence of BundleEntry values")
        if not 0 < len(self.files) <= MAX_BUNDLE_FILES:
            raise BundleManifestError("bundle inventory is empty or too large")
        if any(type(entry) is not BundleEntry for entry in self.files):
            raise BundleManifestError("files must contain only BundleEntry values")
        ordered = tuple(sorted(self.files, key=lambda entry: entry.path))
        if len({entry.path for entry in ordered}) != len(ordered):
            raise BundleManifestError("duplicate paths in bundle manifest")
        object.__setattr__(self, "files", ordered)

    @property
    def paths(self) -> tuple[str, ...]:
        """Required paths in canonical order."""
        return tuple(entry.path for entry in self.files)

    @classmethod
    def from_root(cls, root: str | os.PathLike[str], required_paths: Iterable[str]) -> BundleManifest:
        """Inventory an explicit file set without following member symlinks."""
        names = _required_names(required_paths)
        base = Path(root)
        with _open_root(base) as root_fd:
            entries = tuple(BundleEntry(name, *_measure(base, root_fd, name)) for name in names)
        return cls(entries)

    @classmethod
    def from_bytes(cls, payload: bytes) -> BundleManifest:
        """Parse strict bounded UTF-8 JSON, without inferring trust in its source."""
        if type(payload) is not bytes or not 0 < len(payload) <= MAX_MANIFEST_BYTES:
            raise BundleManifestError("manifest must be nonempty bytes within the size limit")
        try:
            obj = json.loads(
                payload.decode("utf-8"),
                object_pairs_hook=_object_from_pairs,
                parse_constant=_reject_json_constant,
            )
        except BundleManifestError:
            raise
        except (UnicodeError, ValueError, RecursionError) as exc:
            raise BundleManifestError("invalid bundle manifest JSON") from exc
        if type(obj) is not dict or set(obj) != _MANIFEST_FIELDS:
            raise BundleManifestError("manifest fields do not match the supported schema")
        if type(obj["schema_version"]) is not int or obj["schema_version"] != SCHEMA_VERSION:
            raise BundleManifestError("unsupported schema_version")
        if type(obj["files"]) is not list or not 0 < len(obj["files"]) <= MAX_BUNDLE_FILES:
            raise BundleManifestError("files must be a nonempty JSON array within the file limit")
        entries = []
        for record in obj["files"]:
            if type(record) is not dict or set(record) != _ENTRY_FIELDS:
                raise BundleManifestError("bundle file fields do not match the supported schema")
            entries.append(BundleEntry(record["path"], record["exact_byte_size"], record["sha256"]))
        return cls(tuple(entries), obj["schema_version"])

    from_json_bytes = from_bytes

    def to_bytes(self) -> bytes:
        """Emit canonical JSON bytes: stable field and file order, no newline."""
        output = json.dumps(
            {
                "schema_version": self.schema_version,
                "files": [
                    {"path": entry.path, "exact_byte_size": entry.exact_byte_size, "sha256": entry.sha256}
                    for entry in self.files
                ],
            },
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        if len(output) > MAX_MANIFEST_BYTES:
            raise BundleManifestError("manifest exceeds the encoded byte limit")
        return output

    def verify(
        self, root: str | os.PathLike[str], *, required_paths: Iterable[str] | None = None
    ) -> None:
        """Raise on the first invalid member. Missing members raise FileNotFoundError.

        Supply independently configured paths to require an exact inventory,
        not merely the entries named by the manifest. Unlisted directory files
        are never read. Keep the validated bundle stable when loading it later.
        The native extension, when installed, verifies the same metadata.
        """
        if required_paths is not None and self.paths != _required_names(required_paths):
            raise BundleManifestError("manifest paths do not match the configured required files")
        base = Path(root)
        try:
            core = importlib.import_module("shieldtorch._core")
        except ModuleNotFoundError as exc:
            if exc.name != "shieldtorch._core":
                raise
        else:
            entries = tuple((entry.path, entry.exact_byte_size, entry.sha256) for entry in self.files)
            try:
                core.verify_bundle(os.fspath(base), entries)
            except core.BundleVerificationError as exc:
                raise BundleIntegrityError(str(exc)) from exc
            return
        with _open_root(base) as root_fd:
            for entry in self.files:
                _, digest = _measure(base, root_fd, entry.path, entry.exact_byte_size)
                if digest != entry.sha256:
                    raise BundleIntegrityError(f"SHA-256 mismatch for {entry.path!r}")


__all__ = [
    "BundleEntry",
    "BundleIntegrityError",
    "BundleManifest",
    "BundleManifestError",
    "MAX_BUNDLE_FILES",
    "MAX_MANIFEST_BYTES",
    "SCHEMA_VERSION",
]
