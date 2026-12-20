"""Trusted, external metadata for the headerless native ``.shield`` arena.

The manifest is configuration, not a signature. Obtain it from an operator
or from a verified enclosing bundle. Arena content is a tightly packed
little-endian FP16/FP32 buffer; names and keys are not stored in it or in
this manifest. Schema v1's existing FP32 records remain valid; records
with dtype float16 require a reader with FP16 support. The source
manifest digest, when present, refers to the verified pre-pack inventory,
never to an arena produced using that digest. The file digest here identifies
only the final arena bytes.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_TENSORS = 16384
MAX_RANK = 32
_MAX_ARENA_BYTES = 16 << 30
_DTYPE_BYTES = {"float16": 2, "float32": 4}
_BYTE_ALIGNMENT = 2
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FIELDS = frozenset({"schema_version", "arena_file", "exact_byte_size", "sha256", "basis_source_sha256", "tensors"})
_NATIVE_FIELDS = frozenset({"slot", "offset", "exact_byte_size", "shape"})
_TENSOR_FIELDS = _NATIVE_FIELDS | {"dtype", "basis"}


class ArenaManifestError(ValueError):
    """Invalid arena metadata or format."""


def _integer(label: str, value: object, *, minimum: int = 0, maximum: int = _MAX_ARENA_BYTES) -> None:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ArenaManifestError(f"{label} must be an integer in [{minimum}, {maximum}]")


def _digest(label: str, value: object) -> None:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise ArenaManifestError(f"{label} must be 64 lowercase hexadecimal characters")


def _filename(value: object) -> None:
    if (
        type(value) is not str
        or not value.isprintable()
        or not value.endswith(".shield")
        or len(value) <= len(".shield")
        or any(c in value for c in "/\\:")
        or len(value.encode("utf-8")) > 255
    ):
        raise ArenaManifestError("arena_file must be a plain relative .shield filename")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ArenaManifestError(f"duplicate JSON field: {key!r}")
        result[key] = value
    return result


def _reject_constant(_: str) -> object:
    raise ArenaManifestError("nonfinite JSON value in arena manifest")


@dataclass(frozen=True, slots=True)
class ArenaTensor:
    """One numeric tensor slot, measured in bytes relative to the file start."""

    slot: int
    offset: int
    exact_byte_size: int
    shape: tuple[int, ...]
    dtype: str = "float32"
    basis: str = "none"

    def __post_init__(self) -> None:
        _integer("slot", self.slot, maximum=MAX_TENSORS - 1)
        _integer("offset", self.offset)
        if type(self.dtype) is not str or self.dtype not in _DTYPE_BYTES:
            raise ArenaManifestError("only float16 or float32 arena tensors are supported")
        item_size = _DTYPE_BYTES[self.dtype]
        _integer("tensor exact_byte_size", self.exact_byte_size, minimum=item_size)
        if self.offset % _BYTE_ALIGNMENT:
            raise ArenaManifestError("tensor offsets must be multiples of two")
        if type(self.shape) not in (tuple, list) or len(self.shape) > MAX_RANK:
            raise ArenaManifestError(f"tensor shape must have rank between 0 and {MAX_RANK}")
        shape = tuple(self.shape)
        for axis in shape:
            _integer("tensor dimension", axis, minimum=1, maximum=_MAX_ARENA_BYTES // item_size)
        # Short-circuit the size calculation when metadata exceeds the byte limit.
        observed_size = item_size
        for axis in shape:
            if axis > _MAX_ARENA_BYTES // observed_size:
                raise ArenaManifestError("tensor shape exceeds the arena byte limit")
            observed_size *= axis
        if observed_size != self.exact_byte_size:
            raise ArenaManifestError("tensor shape does not match exact_byte_size")
        if self.exact_byte_size > _MAX_ARENA_BYTES - self.offset:
            raise ArenaManifestError("tensor range exceeds the arena byte limit")
        if type(self.basis) is not str or self.basis not in {"none", "cayley-v1"}:
            raise ArenaManifestError("unsupported tensor basis")
        if self.basis == "cayley-v1" and len(shape) != 2:
            raise ArenaManifestError("cayley-v1 metadata requires a rank-2 weight")
        object.__setattr__(self, "shape", shape)

    def _native_entry(self) -> dict[str, Any]:
        return {
            "slot": self.slot,
            "offset": self.offset,
            "exact_byte_size": self.exact_byte_size,
            "shape": list(self.shape),
            "dtype": self.dtype,
        }


@dataclass(frozen=True, slots=True)
class ArenaManifest:
    """Canonical layout for a native tensor file, with no embedded layer names."""

    arena_file: str
    exact_byte_size: int
    sha256: str
    basis_source_sha256: str | None
    tensors: tuple[ArenaTensor, ...]
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != SCHEMA_VERSION:
            raise ArenaManifestError("unsupported arena schema_version")
        _filename(self.arena_file)
        _integer("arena exact_byte_size", self.exact_byte_size, minimum=_BYTE_ALIGNMENT)
        _digest("sha256", self.sha256)
        if type(self.tensors) not in (tuple, list) or not 0 < len(self.tensors) <= MAX_TENSORS:
            raise ArenaManifestError("tensor table is empty or too large")
        entries = tuple(self.tensors)
        cursor = 0
        for slot, entry in enumerate(entries):
            if type(entry) is not ArenaTensor:
                raise ArenaManifestError("tensors must contain only ArenaTensor values")
            if entry.slot != slot or entry.offset != cursor:
                raise ArenaManifestError("tensor slots and offsets must form an ordered, contiguous arena")
            cursor += entry.exact_byte_size
            if cursor > self.exact_byte_size:
                raise ArenaManifestError("tensor table exceeds arena exact_byte_size")
        if cursor != self.exact_byte_size:
            raise ArenaManifestError("tensor table must cover arena exact_byte_size")
        if self.basis_source_sha256 is not None:
            _digest("basis_source_sha256", self.basis_source_sha256)
        elif any(entry.basis != "none" for entry in entries):
            raise ArenaManifestError("cayley-v1 tensors require basis_source_sha256")
        object.__setattr__(self, "tensors", entries)

    @classmethod
    def from_bytes(cls, payload: bytes) -> ArenaManifest:
        """Decode the versioned schema without inferring trust in its source."""
        if type(payload) is not bytes or not 0 < len(payload) <= MAX_MANIFEST_BYTES:
            raise ArenaManifestError("arena manifest must be nonempty bytes within the size limit")
        try:
            obj = json.loads(
                payload.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_reject_constant
            )
        except ArenaManifestError:
            raise
        except (UnicodeError, ValueError, RecursionError) as err:
            raise ArenaManifestError("invalid arena manifest JSON") from err
        if type(obj) is not dict or set(obj) != _FIELDS:
            raise ArenaManifestError("arena manifest fields do not match the supported schema")
        records = obj["tensors"]
        if type(records) is not list or not 0 < len(records) <= MAX_TENSORS:
            raise ArenaManifestError("tensors must be a nonempty JSON array within the tensor limit")
        entries = []
        for record in records:
            if type(record) is not dict or set(record) != _TENSOR_FIELDS or type(record["shape"]) is not list:
                raise ArenaManifestError("arena tensor fields do not match the supported schema")
            entries.append(ArenaTensor(**record))
        return cls(
            obj["arena_file"], obj["exact_byte_size"], obj["sha256"], obj["basis_source_sha256"],
            tuple(entries), obj["schema_version"],
        )

    @classmethod
    def from_native_entries(
        cls,
        arena_file: str,
        exact_byte_size: int,
        sha256: str,
        entries: Sequence[Mapping[str, Any]],
        *,
        basis_source_sha256: str | None = None,
        basis_by_slot: Mapping[int, str] | None = None,
    ) -> ArenaManifest:
        """Attach optional explicit basis metadata to spans returned by the writer."""
        if type(entries) not in (tuple, list) or not 0 < len(entries) <= MAX_TENSORS:
            raise ArenaManifestError("native entries must be a nonempty bounded sequence")
        bases = {} if basis_by_slot is None else dict(basis_by_slot)
        if any(type(slot) is not int or not 0 <= slot < len(entries) for slot in bases):
            raise ArenaManifestError("basis_by_slot references an invalid tensor slot")
        tensors = []
        for record in entries:
            if not isinstance(record, Mapping) or set(record) not in (_NATIVE_FIELDS, _NATIVE_FIELDS | {"dtype"}):
                raise ArenaManifestError("native writer returned an invalid tensor record")
            slot = record["slot"]
            _integer("slot", slot, maximum=len(entries) - 1)
            tensors.append(
                ArenaTensor(
                    slot, record["offset"], record["exact_byte_size"], record["shape"],
                    record.get("dtype", "float32"), bases.get(slot, "none"),
                )
            )
        return cls(arena_file, exact_byte_size, sha256, basis_source_sha256, tuple(tensors))

    def to_bytes(self) -> bytes:
        """Emit stable ASCII JSON with exact fields, stable key order and no newline."""
        output = json.dumps(
            {
                "schema_version": self.schema_version,
                "arena_file": self.arena_file,
                "exact_byte_size": self.exact_byte_size,
                "sha256": self.sha256,
                "basis_source_sha256": self.basis_source_sha256,
                "tensors": [dict(entry._native_entry(), basis=entry.basis) for entry in self.tensors],
            },
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        if len(output) > MAX_MANIFEST_BYTES:
            raise ArenaManifestError("arena manifest exceeds the encoded byte limit")
        return output

    def tensor_entry(self, slot: int) -> ArenaTensor:
        """Return the immutable metadata for a numeric slot."""
        _integer("slot", slot, maximum=len(self.tensors) - 1)
        return self.tensors[slot]

    def load(self, root: str | os.PathLike[str]) -> Any:
        """Open and verify via the compiled C++ backend; no PyTorch fallback.

        Use an operator-controlled root and stable files. The loader rechecks
        the physical byte extent, SHA-256 and tensor ranges in native code.
        """
        base = Path(root)
        if not stat.S_ISDIR(base.lstat().st_mode):
            raise ArenaManifestError("arena root must be a real directory, not a symlink")
        core = importlib.import_module("shieldtorch._core")
        return core.load_shield_arena(
            str(base / self.arena_file), [entry._native_entry() for entry in self.tensors],
            self.exact_byte_size, self.sha256,
        )
