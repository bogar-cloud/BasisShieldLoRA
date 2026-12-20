"""Discover an explicit, local ShieldTorch bundle without loading a model.

This module inventories a staged directory, not an installed environment or
the Hugging Face cache. Stage regular copies of the runtime, config JSON and
weights. Hidden directories and Python caches are not bundle members. Use the
result to build a manifest, and serve it from a stable, read-only snapshot.
"""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Iterable, Iterator
from pathlib import Path, PurePosixPath

from shieldtorch.manifest import (
    MAX_BUNDLE_FILES,
    BundleIntegrityError,
    BundleManifestError,
    _member_name,
    _object_from_pairs,
    _open_member,
    _open_root,
    _reject_json_constant,
)

_PACKAGE_INIT = "shieldtorch/__init__.py"
_HF_WEIGHT_SUFFIXES = frozenset({".safetensors", ".bin", ".pt", ".pth"})
_WEIGHT_SUFFIXES = _HF_WEIGHT_SUFFIXES | {".shield"}
_INDEX_SUFFIXES = tuple(suffix + ".index.json" for suffix in sorted(_HF_WEIGHT_SUFFIXES))
_MAX_INDEX_BYTES = 16 * 1024 * 1024
_MAX_DISCOVERED_ENTRIES = 250_000
_MAX_DIRECTORY_DEPTH = 64


def _is_index(name: str) -> bool:
    return name.endswith(_INDEX_SUFFIXES)


def _is_weight(name: str) -> bool:
    return PurePosixPath(name).suffix in _WEIGHT_SUFFIXES


def _is_runtime_module(name: str) -> bool:
    return name.startswith("shieldtorch/") and name.endswith(".py")


def _is_model_config(name: str) -> bool:
    filename = PurePosixPath(name).name
    return filename == "config.json" or filename.endswith("_config.json")


def _walk(root: Path, manifest_path: str | None) -> Iterator[str]:
    pending = [(root, "", 0)]
    seen = 0
    while pending:
        directory, prefix, depth = pending.pop()
        if depth > _MAX_DIRECTORY_DEPTH:
            raise BundleManifestError("bundle directory nesting is too deep")
        if not stat.S_ISDIR(directory.lstat().st_mode):
            raise BundleIntegrityError(f"expected a regular bundle directory: {prefix!r}")
        with os.scandir(directory) as children:
            for entry in children:
                seen += 1
                if seen > _MAX_DISCOVERED_ENTRIES:
                    raise BundleManifestError("bundle directory contains too many entries")
                name = f"{prefix}/{entry.name}" if prefix else entry.name
                if name == manifest_path or entry.name.startswith(".") or entry.name == "__pycache__":
                    continue
                mode = entry.stat(follow_symlinks=False).st_mode
                if stat.S_ISLNK(mode):
                    raise BundleIntegrityError(f"stage a regular copy, not a symlink: {name!r}")
                if stat.S_ISDIR(mode):
                    pending.append((Path(entry.path), _member_name(name), depth + 1))
                elif _is_runtime_module(name) or name.endswith(".json") or _is_weight(name):
                    if not stat.S_ISREG(mode):
                        raise BundleIntegrityError(f"expected a regular bundle file: {name!r}")
                    yield _member_name(name)


def _source_names(source_paths: Iterable[str]) -> set[str]:
    if isinstance(source_paths, (str, bytes, bytearray)):
        raise BundleManifestError("source_paths must be an iterable of root-relative Python paths")
    result: set[str] = set()
    try:
        for path in source_paths:
            name = _member_name(path)
            if not name.endswith(".py"):
                raise BundleManifestError("explicit source paths must name Python files")
            result.add(name)
            if len(result) > MAX_BUNDLE_FILES:
                raise BundleManifestError("bundle has too many source files")
    except TypeError as exc:
        raise BundleManifestError("source_paths must be an iterable of root-relative Python paths") from exc
    return result


def _index_shards(root: Path, root_fd: int | None, name: str) -> set[str]:
    with _open_member(root, root_fd, name) as stream:
        payload = stream.read(_MAX_INDEX_BYTES + 1)
    if not 0 < len(payload) <= _MAX_INDEX_BYTES:
        raise BundleManifestError(f"weight index is empty or too large: {name!r}")
    try:
        data = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_object_from_pairs,
            parse_constant=_reject_json_constant,
        )
    except (ValueError, RecursionError) as exc:
        raise BundleManifestError(f"invalid weight index JSON: {name!r}") from exc
    weight_map = data.get("weight_map") if type(data) is dict else None
    if type(weight_map) is not dict or not weight_map:
        raise BundleManifestError(f"weight index must contain a nonempty weight_map: {name!r}")

    parent, _, _ = name.rpartition("/")
    shards: set[str] = set()
    for member in weight_map.values():
        member = _member_name(member)
        if not _is_weight(member):
            raise BundleManifestError(f"weight index entries must name supported weight files: {name!r}")
        shards.add(_member_name(f"{parent}/{member}" if parent else member))
        if len(shards) > MAX_BUNDLE_FILES:
            raise BundleManifestError("weight index lists too many shards")
    return shards


def discover_required_paths(
    root: str | os.PathLike[str],
    *,
    source_paths: Iterable[str] = (),
    manifest_path: str | None = None,
) -> tuple[str, ...]:
    """Return sorted required paths relative to an explicitly staged root.

    Includes runtime ``.py`` files, JSON metadata, ordinary model weight files,
    every shard named in a weight index, and explicit generated Python sources.
    The optional ``manifest_path`` is the output path and is not hashed into its
    own manifest. Index-listed shards are returned even when missing, so
    ``BundleManifest.from_root`` can report the exact missing file.
    """
    base = Path(root)
    sources = _source_names(source_paths)
    if manifest_path is not None:
        manifest_path = _member_name(manifest_path)
        if (
            not manifest_path.endswith(".json")
            or manifest_path in sources
            or _is_index(manifest_path)
            or _is_model_config(manifest_path)
        ):
            raise BundleManifestError("manifest output must be a separate JSON file, not a bundle input")

    with _open_root(base) as root_fd:
        # A missing staging package is a concrete missing-file error.
        with _open_member(base, root_fd, _PACKAGE_INIT):
            pass
        files = set(sources)
        for name in _walk(base, manifest_path):
            files.add(name)
            if len(files) > MAX_BUNDLE_FILES:
                raise BundleManifestError("bundle has too many files")
        configs = {name for name in files if _is_model_config(name)}
        if not configs:
            raise FileNotFoundError("staged bundle has no config.json or *_config.json")
        for name in sorted(name for name in files if _is_index(name)):
            files.update(_index_shards(base, root_fd, name))
            if len(files) > MAX_BUNDLE_FILES:
                raise BundleManifestError("bundle has too many files")
        if not any(_is_weight(name) for name in files):
            raise FileNotFoundError("staged bundle has no supported weight files or shard inventory")
    return tuple(sorted(files))
