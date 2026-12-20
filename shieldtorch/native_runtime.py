"""Use verified CPU FP32 arena slots through the native kernels.

This is an explicit NumPy interface, not a PyTorch replacement API. Raw
arrays supplied directly to a layer are copied; verified arena views are
shared with the native arena. No operation loads or falls back to Torch.
Role validation, bundle provenance and model arithmetic remain separate.
"""

from __future__ import annotations

import hashlib
import hmac
import importlib
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from .arena import MAX_MANIFEST_BYTES, ArenaManifest, ArenaManifestError
from .bundle import VerifiedBundle

__all__ = ["Linear", "NativeRuntime", "RMSNorm"]


def _core() -> Any:
    try:
        return importlib.import_module("shieldtorch._core")
    except ModuleNotFoundError as exc:
        if exc.name != "shieldtorch._core":
            raise
        raise ImportError("the shieldtorch C++ extension is required for native execution") from exc


def _array(value: object, name: str, rank: int) -> np.ndarray:
    # Do not call asarray(), which could implicitly copy tensors from other runtimes.
    if not isinstance(value, np.ndarray) or value.dtype != np.dtype(np.float32):
        raise TypeError(f"{name} must be a native-endian float32 NumPy ndarray")
    if value.ndim != rank or any(axis <= 0 for axis in value.shape):
        raise ValueError(f"{name} must be a rank-{rank} array with positive dimensions")
    if not (value.flags.c_contiguous and value.flags.aligned):
        raise ValueError(f"{name} must be C-contiguous and aligned")
    return value


def _constant(value: np.ndarray) -> np.ndarray:
    # Use immutable backing bytes, so array views cannot make a parameter writeable.
    return np.frombuffer(value.tobytes(order="C"), dtype=np.float32).reshape(value.shape)


class Linear:
    """CPU FP32 linear projection; weights are `[out_features, in_features]`."""

    __slots__ = ("_weight", "_bias", "_basis", "_op")

    def __init__(self, weight: np.ndarray, bias: np.ndarray | None = None) -> None:
        self._init(weight, bias, basis=None, copy=True)

    @classmethod
    def _from_arena(cls, weight: np.ndarray, bias: np.ndarray | None, basis: Any) -> Linear:
        layer = cls.__new__(cls)
        layer._init(weight, bias, basis=basis, copy=False)
        return layer

    def _init(self, weight: np.ndarray, bias: np.ndarray | None, *, basis: Any, copy: bool) -> None:
        weight = _array(weight, "weight", 2)
        if bias is not None:
            bias = _array(bias, "bias", 1)
            if bias.shape != (weight.shape[0],):
                raise ValueError("bias shape must match the linear output width")
        self._op = _core().fused_shield_linear
        self._weight = _constant(weight) if copy else weight
        self._bias = _constant(bias) if copy and bias is not None else bias
        self._basis = basis

    @property
    def in_features(self) -> int:
        return int(self._weight.shape[1])

    @property
    def out_features(self) -> int:
        return int(self._weight.shape[0])

    def forward(self, x: np.ndarray) -> np.ndarray:
        if self._basis is not None:
            x = self._basis.apply(x)
        return self._op(x, self._weight, self._bias)

    __call__ = forward


class RMSNorm:
    """CPU FP32 RMS normalization over the last axis, followed by scaling."""

    __slots__ = ("_weight", "_eps", "_op")

    def __init__(self, weight: np.ndarray, eps: float = 1e-5) -> None:
        self._init(weight, eps, copy=True)

    @classmethod
    def _from_arena(cls, weight: np.ndarray, eps: float) -> RMSNorm:
        layer = cls.__new__(cls)
        layer._init(weight, eps, copy=False)
        return layer

    def _init(self, weight: np.ndarray, eps: float, *, copy: bool) -> None:
        weight = _array(weight, "weight", 1)
        if type(eps) not in (int, float):
            raise TypeError("eps must be a real number")
        try:
            finite = math.isfinite(eps)
        except OverflowError as exc:
            raise ValueError("eps must be finite and positive") from exc
        if not finite or eps <= 0:
            raise ValueError("eps must be finite and positive")
        self._op = _core().fused_shield_rmsnorm
        self._weight = _constant(weight) if copy else weight
        self._eps = float(eps)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self._op(x, self._weight, self._eps)

    __call__ = forward


class NativeRuntime:
    """Verified native arena and prebuilt input bases for numeric layers.

    The operator supplies a trusted arena manifest directly or via an
    enclosing verified bundle. A manifest read from an arbitrary path is not
    an authority. The runtime keeps native basis objects, not the input key.
    """

    __slots__ = ("_manifest", "_arena", "_bases")

    def __init__(
        self,
        root: str | os.PathLike[str],
        trusted_manifest: ArenaManifest,
        *,
        key: bytes | None = None,
    ) -> None:
        if not isinstance(trusted_manifest, ArenaManifest):
            raise TypeError("trusted_manifest must be an ArenaManifest")
        if key is not None:
            if type(key) is not bytes:
                raise TypeError("key must be bytes")
            if not 32 <= len(key) <= 4096:
                raise ValueError("key must contain 32 to 4096 bytes")
        keyed = tuple(entry for entry in trusted_manifest.tensors if entry.basis == "cayley-v1")
        if keyed and key is None:
            raise ValueError("cayley-v1 weights require an explicit operator key")

        core = _core()
        arena = trusted_manifest.load(root)
        bases = {
            entry.slot: core.InputBasis(
                entry.shape[-1], key, trusted_manifest.basis_source_sha256, entry.slot
            )
            for entry in keyed
        }
        self._manifest = trusted_manifest
        self._arena = arena
        self._bases = bases

    @classmethod
    def from_manifest(
        cls, root: str | os.PathLike[str], trusted_manifest: ArenaManifest, *, key: bytes | None = None,
    ) -> NativeRuntime:
        return cls(root, trusted_manifest, key=key)

    @classmethod
    def from_bundle(
        cls, bundle: VerifiedBundle, arena_manifest_member: str, *, key: bytes | None = None,
    ) -> NativeRuntime:
        """Bind within `BundleGate.initialize`, before publishing the verified bundle."""
        if not isinstance(bundle, VerifiedBundle):
            raise TypeError("bundle must be a VerifiedBundle")
        path: Path = bundle.path(arena_manifest_member)
        files = {entry.path: entry for entry in bundle.manifest.files}
        index_member = files[arena_manifest_member]
        if not 0 < index_member.exact_byte_size <= MAX_MANIFEST_BYTES:
            raise ArenaManifestError("arena manifest is outside the encoded byte limit")
        # Authenticate the bytes actually parsed, not merely a prior lookup of the path.
        # The enclosing bundle still requires an operator-controlled read-only snapshot.
        with path.open("rb") as stream:
            data = stream.read(index_member.exact_byte_size + 1)
        if len(data) != index_member.exact_byte_size or not hmac.compare_digest(
            hashlib.sha256(data).hexdigest(), index_member.sha256
        ):
            raise ArenaManifestError("arena manifest does not match the verified bundle member")
        manifest = ArenaManifest.from_bytes(data)
        bundle.path(manifest.arena_file)
        arena_member = files[manifest.arena_file]
        if (
            arena_member.exact_byte_size != manifest.exact_byte_size
            or not hmac.compare_digest(arena_member.sha256, manifest.sha256)
        ):
            raise ArenaManifestError("arena metadata does not match the verified bundle member")
        return cls(bundle.root, manifest, key=key)

    @property
    def manifest(self) -> ArenaManifest:
        return self._manifest

    def tensor(self, slot: int) -> np.ndarray:
        """Return a read-only native view of a plain (non-transformed) slot."""
        entry = self._manifest.tensor_entry(slot)
        if entry.basis != "none":
            raise ValueError("cayley-v1 slots must be used as native linear weights")
        return self._arena.tensor(slot)

    def linear(self, weight_slot: int, bias_slot: int | None = None) -> Linear:
        self._manifest.tensor_entry(weight_slot)
        weight = self._arena.tensor(weight_slot)
        bias = self.tensor(bias_slot) if bias_slot is not None else None
        return Linear._from_arena(weight, bias, self._bases.get(weight_slot))

    def rmsnorm(self, weight_slot: int, eps: float = 1e-5) -> RMSNorm:
        return RMSNorm._from_arena(self.tensor(weight_slot), eps)
