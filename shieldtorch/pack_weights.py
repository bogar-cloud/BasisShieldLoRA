"""Convert trusted floating-point weights into a native ShieldTorch arena.

The output contains no tensor names. Slots follow lexical source tensor-name
order. A separate JSON manifest describes the offsets and exact output digest.
Storage defaults to FP32; passing ``--dtype float16`` explicitly selects FP16.
This format is not encryption. A caller-provided digest for optional basis
conversion refers to the trusted *input manifest*, not to the output arena.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import os
import pickle
import re
import stat
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .arena import ArenaManifest

_MAX_KEY_BYTES = 4096
_MIN_KEY_BYTES = 32
_MAX_ARENA_BYTES = 16 * 1024**3
_MAX_TENSORS = 16_384
_SHA256 = re.compile(r"[0-9a-f]{64}")
_STORAGE_DTYPES = ("float32", "float16")


class WeightPackingError(ValueError):
    """The input is outside the supported offline packing profile."""


def _regular_source(value: str | os.PathLike[str]) -> Path:
    path = Path(value)
    if path.suffix not in (".safetensors", ".bin"):
        raise WeightPackingError("source must end in .safetensors or .bin")
    if not stat.S_ISREG(path.lstat().st_mode):
        raise WeightPackingError("source must be a regular file, not a symlink")
    return path


def _new_output(value: str | os.PathLike[str], suffix: str) -> Path:
    given = Path(value)
    final = given.parent.resolve(strict=True) / given.name
    if final.suffix != suffix:
        raise WeightPackingError(f"output path must end in {suffix}")
    if not final.parent.is_dir():
        raise WeightPackingError(f"output directory does not exist: {final.parent}")
    try:
        final.lstat()
    except FileNotFoundError:
        return final
    raise FileExistsError(f"refusing to overwrite: {final}")


def _read_private_key(path: str | os.PathLike[str], *, label: str = "basis key") -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise WeightPackingError(f"{label} must be a private regular file")
        if stat.S_IMODE(info.st_mode) & 0o077:
            raise WeightPackingError(f"{label} file must have no group or other permissions (use 0600)")
        if hasattr(os, "geteuid") and info.st_uid != os.geteuid():
            raise WeightPackingError(f"{label} file must be owned by the operator")
        key = stream.read(_MAX_KEY_BYTES + 1)
    if not _MIN_KEY_BYTES <= len(key) <= _MAX_KEY_BYTES:
        raise WeightPackingError(f"{label} must contain {_MIN_KEY_BYTES} to {_MAX_KEY_BYTES} raw bytes")
    return key


def _native_packer():
    try:
        return importlib.import_module("shieldtorch._core")
    except ModuleNotFoundError as exc:
        if exc.name != "shieldtorch._core":
            raise
        raise WeightPackingError("install the native ShieldTorch extension before packing weights") from exc


def _read_tensors(path: Path, trusted_bin: bool) -> tuple[Mapping, object | None]:
    if path.suffix == ".safetensors":
        try:
            from safetensors import SafetensorError
            from safetensors.numpy import load_file
        except ImportError as exc:
            raise WeightPackingError("install safetensors to pack .safetensors files") from exc
        # Safetensors' NumPy loader delegates BF16 dtype resolution to NumPy.
        # Register the maintained optional dtype before reading BF16 files.
        try:
            import ml_dtypes  # noqa: F401
        except ModuleNotFoundError as exc:
            if exc.name != "ml_dtypes":
                raise
        try:
            return load_file(str(path)), None
        except SafetensorError as exc:
            raise WeightPackingError("invalid safetensors input") from exc
        except TypeError as exc:
            if "bfloat16" not in str(exc):
                raise
            raise WeightPackingError("install ml-dtypes to pack BF16 .safetensors without PyTorch") from exc

    if not trusted_bin:
        raise WeightPackingError(".bin conversion requires --trusted-bin for an operator-trusted file")
    try:
        import torch
    except ImportError as exc:
        raise WeightPackingError(".bin conversion requires PyTorch in the offline packing environment") from exc
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise WeightPackingError(".bin source must be a regular file")
        # Never retry with weights_only=False; conversion is not a loader for
        # arbitrary Python objects or untrusted pickle files.
        try:
            state = torch.load(stream, map_location="cpu", weights_only=True)
        except (RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as exc:
            raise WeightPackingError("invalid tensor-only .bin input") from exc
    return state, torch


def _linear_set(linear_names: Iterable[str]) -> set[str]:
    if isinstance(linear_names, (str, bytes)):
        raise WeightPackingError("linear_names must be a collection of tensor names")
    selected: set[str] = set()
    for name in linear_names:
        if type(name) is not str or not name:
            raise WeightPackingError("each selected linear tensor must have a nonempty string name")
        if name in selected:
            raise WeightPackingError(f"duplicate linear tensor selection: {name!r}")
        selected.add(name)
    return selected


def _storage_array(value, *, np, name: str, dtype: str):
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.require(value, dtype=dtype, requirements=["C", "A"])
    if not np.isfinite(array).all():
        raise WeightPackingError(f"nonfinite values or {dtype} overflow for {name!r}")
    return array


def _normalize_tensor(value, *, np, torch, name: str, dtype: str):
    if torch is not None:
        if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
            raise WeightPackingError(f"expected a dense tensor for {name!r}")
        if value.device.type != "cpu" or value.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise WeightPackingError(f"expected CPU FP16, BF16 or FP32 for {name!r}")
        torch_dtype = torch.float16 if dtype == "float16" else torch.float32
        value = value.detach().to(dtype=torch_dtype).contiguous().numpy()
    if not isinstance(value, np.ndarray) or not (
        (value.dtype.kind == "f" and value.dtype.itemsize in (2, 4))
        or value.dtype.name == "bfloat16"
    ):
        raise WeightPackingError(f"expected an FP16, BF16 or FP32 ndarray for {name!r}")
    if any(d == 0 for d in value.shape):
        raise WeightPackingError(f"empty tensor dimensions are not supported for {name!r}")
    return _storage_array(value, np=np, name=name, dtype=dtype)


def _measure(path: Path) -> tuple[int, str]:
    size = 0
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _remove_ours(final: Path, staged: Path) -> None:
    try:
        if os.path.samestat(final.lstat(), staged.lstat()):
            final.unlink()
    except OSError:
        # Keep the error that interrupted the two-file publication.
        pass


def _prepare_request(
    output: str | os.PathLike[str],
    manifest: str | os.PathLike[str],
    *,
    linear_names: Iterable[str],
    basis_key_file: str | os.PathLike[str] | None,
    source_digest_hex: str | None,
    dtype: str,
) -> tuple[Path, Path, set[str], bytes | None]:
    if type(dtype) is not str or dtype not in _STORAGE_DTYPES:
        raise WeightPackingError("storage dtype must be 'float32' or 'float16'")
    dest = _new_output(output, ".shield")
    index = _new_output(manifest, ".json")
    if dest.parent != index.parent:
        raise WeightPackingError("arena and manifest must be in the same directory")

    selected = _linear_set(linear_names)
    if selected:
        if basis_key_file is None or type(source_digest_hex) is not str or not _SHA256.fullmatch(source_digest_hex):
            raise WeightPackingError("basis conversion needs a private key file and a lowercase pre-pack SHA-256")
        key = _read_private_key(basis_key_file)
    else:
        if basis_key_file is not None or source_digest_hex is not None:
            raise WeightPackingError("basis key and pre-pack SHA-256 require explicit --linear selections")
        key = None
    return dest, index, selected, key


def _pack_prepared(
    state: Mapping,
    torch,
    dest: Path,
    index: Path,
    selected: set[str],
    key: bytes | None,
    source_digest_hex: str | None,
    dtype: str,
) -> ArenaManifest:
    native = _native_packer()
    import numpy as np

    from .arena import ArenaManifest

    if not isinstance(state, Mapping) or not 1 <= len(state) <= _MAX_TENSORS:
        raise WeightPackingError("expected a nonempty flat state dictionary of at most 16384 tensors")
    if any(type(name) is not str or not name for name in state):
        raise WeightPackingError("source tensor names must be nonempty strings")
    missing = selected.difference(state)
    if missing:
        raise WeightPackingError(f"selected linear tensor not found: {min(missing)!r}")

    arrays = []
    basis_by_slot = {}
    byte_count = 0
    for slot, name in enumerate(sorted(state)):
        # Keep the existing transform in FP32, then optionally round the
        # transformed weights at the serialization boundary.
        array = _normalize_tensor(
            state[name], np=np, torch=torch, name=name,
            dtype="float32" if name in selected else dtype,
        )
        if name in selected:
            if array.ndim != 2:
                raise WeightPackingError(f"linear basis conversion requires rank-2 weights: {name!r}")
            array = native.apply_input_basis(array, key, source_digest_hex, slot)
            array = _storage_array(array, np=np, name=name, dtype=dtype)
            basis_by_slot[slot] = "cayley-v1"
        byte_count += array.nbytes
        if byte_count > _MAX_ARENA_BYTES:
            raise WeightPackingError("packed arena exceeds 16 GiB")
        arrays.append(array)

    # Stage in one private directory on the destination filesystem. Link
    # each completed output into place without replacing an existing path.
    with tempfile.TemporaryDirectory(prefix=".shieldtorch-pack-", dir=dest.parent) as tmp:
        staged_arena = Path(tmp) / "arena.shield"
        staged_index = Path(tmp) / "manifest.json"
        entries = native.write_shield_arena(staged_arena, arrays)
        size, digest = _measure(staged_arena)
        if size != byte_count:
            raise WeightPackingError("native writer returned an unexpected arena size")
        result = ArenaManifest.from_native_entries(
            dest.name, size, digest, entries,
            basis_source_sha256=source_digest_hex, basis_by_slot=basis_by_slot,
        )
        with os.fdopen(os.open(staged_index, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
            stream.write(result.to_bytes())
        os.link(staged_arena, dest)
        try:
            os.link(staged_index, index)
        except BaseException:
            _remove_ours(dest, staged_arena)
            raise
    return result


def pack_weights(
    source: str | os.PathLike[str],
    output: str | os.PathLike[str],
    manifest: str | os.PathLike[str],
    *,
    linear_names: Iterable[str] = (),
    basis_key_file: str | os.PathLike[str] | None = None,
    source_digest_hex: str | None = None,
    trusted_bin: bool = False,
    dtype: str = "float32",
) -> ArenaManifest:
    """Pack one trusted weight file; output paths must be new siblings.

    Slots follow lexical source names, which are not written to the arena or
    its metadata. Selected rank-2 weights are transformed in FP32 using a
    private key and the trusted pre-pack manifest digest. Explicitly choosing
    ``dtype="float16"`` rounds stored values; overflow/nonfinite results fail.
    """
    src = _regular_source(source)
    if type(trusted_bin) is not bool:
        raise WeightPackingError("trusted_bin must be a bool")
    if src.suffix == ".bin" and not trusted_bin:
        raise WeightPackingError(".bin conversion requires --trusted-bin for an operator-trusted file")
    prepared = _prepare_request(
        output, manifest, linear_names=linear_names, basis_key_file=basis_key_file,
        source_digest_hex=source_digest_hex, dtype=dtype,
    )
    state, torch = _read_tensors(src, trusted_bin)
    return _pack_prepared(state, torch, *prepared, source_digest_hex, dtype)


def pack_tensor_state(
    state: Mapping,
    output: str | os.PathLike[str],
    manifest: str | os.PathLike[str],
    *,
    linear_names: Iterable[str] = (),
    basis_key_file: str | os.PathLike[str] | None = None,
    source_digest_hex: str | None = None,
    dtype: str = "float32",
) -> ArenaManifest:
    """Pack trusted, already loaded NumPy tensors using the same numeric slots."""
    prepared = _prepare_request(
        output, manifest, linear_names=linear_names, basis_key_file=basis_key_file,
        source_digest_hex=source_digest_hex, dtype=dtype,
    )
    return _pack_prepared(state, None, *prepared, source_digest_hex, dtype)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["qwen2"]:
        from .pack_qwen2 import main as qwen2_main

        return qwen2_main(arguments[1:], prog=f"{Path(sys.argv[0]).name} qwen2")
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="For a complete Qwen2 snapshot and optional vocabulary row layout: %(prog)s qwen2 --help",
    )
    parser.add_argument("source", type=Path, help="trusted .safetensors or explicitly approved tensor-only .bin")
    parser.add_argument("--output", type=Path, required=True, help="new .shield arena")
    parser.add_argument("--manifest", type=Path, required=True, help="new JSON manifest beside the arena")
    parser.add_argument("--dtype", choices=_STORAGE_DTYPES, default="float32", help="explicit storage dtype (default: float32)")
    parser.add_argument("--trusted-bin", action="store_true", help="permit offline weights_only conversion of a trusted .bin")
    parser.add_argument("--linear", action="append", default=[], metavar="TENSOR", help="rank-2 source tensor for basis conversion; repeat as needed")
    parser.add_argument("--basis-key-file", type=Path, help="private raw basis key file (mode 0600)")
    parser.add_argument("--basis-source-sha256", metavar="HEX", help="trusted pre-pack manifest SHA-256 (not output arena SHA-256)")
    args = parser.parse_args(arguments)
    try:
        pack_weights(
            args.source, args.output, args.manifest, linear_names=args.linear,
            basis_key_file=args.basis_key_file, source_digest_hex=args.basis_source_sha256,
            trusted_bin=args.trusted_bin, dtype=args.dtype,
        )
    except (OSError, ValueError, TypeError, RuntimeError, ImportError) as exc:
        print(f"shieldtorch packing failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
