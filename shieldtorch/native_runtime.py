"""Use verified FP16/FP32 arena slots through explicitly selected native kernels.

This is an explicit NumPy interface, not a PyTorch replacement API. Raw
arrays supplied directly to a layer are copied; verified arena views are
shared with the native arena. CPU operators widen FP16 weights when bound;
Standalone CUDA operators hold their parameters on the selected device
and use NumPy activations at their public boundary. The optional Qwen2 graph
uses its own resident execution path. There is no implicit backend fallback.
No operation loads or falls back to Torch.
Role validation, bundle provenance and model arithmetic remain separate.
"""

from __future__ import annotations

import hashlib
import hmac
import importlib
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from .arena import MAX_MANIFEST_BYTES, ArenaManifest, ArenaManifestError
from .bundle import VerifiedBundle

__all__ = ["Linear", "NativeRuntime", "RMSNorm"]

_FP16 = np.dtype(np.float16)
_FP32 = np.dtype(np.float32)
_MAX_CUDA_INDEX = (1 << 31) - 1
_CUDA_INDEX = re.compile(r"cuda:(0|[1-9][0-9]{0,9})")


def _core() -> Any:
    try:
        return importlib.import_module("shieldtorch._core")
    except ModuleNotFoundError as exc:
        if exc.name != "shieldtorch._core":
            raise
        raise ImportError("the shieldtorch C++ extension is required for native execution") from exc


def _array(value: object, name: str, rank: int, *, allow_half: bool = False) -> np.ndarray:
    # Do not call asarray(), which could implicitly copy tensors from other runtimes.
    dtypes = (_FP32, _FP16) if allow_half else (_FP32,)
    if not isinstance(value, np.ndarray) or value.dtype not in dtypes:
        label = "float16 or float32" if allow_half else "float32"
        raise TypeError(f"{name} must be a native-endian {label} NumPy ndarray")
    if value.ndim != rank or any(axis <= 0 for axis in value.shape):
        raise ValueError(f"{name} must be a rank-{rank} array with positive dimensions")
    if not (value.flags.c_contiguous and value.flags.aligned):
        raise ValueError(f"{name} must be C-contiguous and aligned")
    return value


def _constant(value: np.ndarray) -> np.ndarray:
    # Use immutable backing bytes, so array views cannot make a parameter writeable.
    return np.frombuffer(value.tobytes(order="C"), dtype=np.float32).reshape(value.shape)


def _widen(value: np.ndarray) -> np.ndarray:
    if value.dtype == _FP32:
        return value
    result = value.astype(np.float32, order="C")
    result.setflags(write=False)
    return result


def _activation(x: np.ndarray) -> np.ndarray:
    # Embedding lookup in an FP16 arena yields real NumPy half arrays. Widen only
    # those host arrays; do not make unsupported layouts or runtimes implicit.
    if isinstance(x, np.ndarray) and x.dtype == _FP16:
        if not (x.flags.c_contiguous and x.flags.aligned):
            raise ValueError("input must be C-contiguous and aligned")
        return _widen(x)
    return x


def _cuda_index(device: str) -> int | None:
    if type(device) is not str:
        raise TypeError("device must be a string: 'cpu', 'cuda', or 'cuda:N'")
    if device == "cpu":
        return None
    if device == "cuda":
        return 0
    match = _CUDA_INDEX.fullmatch(device)
    if match is not None:
        index = int(match[1])
        if index <= _MAX_CUDA_INDEX:
            return index
    raise ValueError("device must be 'cpu', 'cuda', or 'cuda:N' with a valid index")


def _require_cuda(core: Any, index: int) -> None:
    if not all(callable(getattr(core, name, None)) for name in ("CudaLinear", "CudaRMSNorm", "cuda_available")):
        raise RuntimeError("native CUDA backend was not built; build with SHIELDTORCH_CUDA=1")
    if not core.cuda_available(index):
        raise RuntimeError(f"native CUDA device cuda:{index} is unavailable")


class Linear:
    """Native linear projection; weights are `[out_features, in_features]`."""

    __slots__ = ("_weight", "_bias", "_basis", "_op", "_cuda")

    def __init__(self, weight: np.ndarray, bias: np.ndarray | None = None) -> None:
        self._init(weight, bias, basis=None, copy=True)

    @classmethod
    def _from_arena(
        cls, weight: np.ndarray, bias: np.ndarray | None, basis: Any, cuda_index: int | None = None,
    ) -> Linear:
        layer = cls.__new__(cls)
        layer._init(weight, bias, basis=basis, copy=False, cuda_index=cuda_index)
        return layer

    def _init(
        self, weight: np.ndarray, bias: np.ndarray | None, *, basis: Any, copy: bool,
        cuda_index: int | None = None,
    ) -> None:
        weight = _array(weight, "weight", 2, allow_half=not copy)
        if bias is not None:
            bias = _array(bias, "bias", 1, allow_half=not copy)
            if bias.shape != (weight.shape[0],):
                raise ValueError("bias shape must match the linear output width")
        core = _core()
        self._cuda = cuda_index is not None
        if self._cuda:
            self._op = core.CudaLinear(weight, bias, cuda_index)
            self._weight = weight
            self._bias = bias
        else:
            self._op = core.fused_shield_linear
            self._weight = _constant(weight) if copy else _widen(weight)
            self._bias = None if bias is None else (_constant(bias) if copy else _widen(bias))
        self._basis = basis

    @property
    def in_features(self) -> int:
        return int(self._weight.shape[1])

    @property
    def out_features(self) -> int:
        return int(self._weight.shape[0])

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = _activation(x)
        if self._basis is not None:
            x = self._basis.apply(x)
        if self._cuda:
            return self._op(x)
        return self._op(x, self._weight, self._bias)

    __call__ = forward


class RMSNorm:
    """Native RMS normalization over the last axis, followed by scaling."""

    __slots__ = ("_weight", "_eps", "_op", "_cuda")

    def __init__(self, weight: np.ndarray, eps: float = 1e-5) -> None:
        self._init(weight, eps, copy=True)

    @classmethod
    def _from_arena(cls, weight: np.ndarray, eps: float, cuda_index: int | None = None) -> RMSNorm:
        layer = cls.__new__(cls)
        layer._init(weight, eps, copy=False, cuda_index=cuda_index)
        return layer

    def _init(self, weight: np.ndarray, eps: float, *, copy: bool, cuda_index: int | None = None) -> None:
        weight = _array(weight, "weight", 1, allow_half=not copy)
        if type(eps) not in (int, float):
            raise TypeError("eps must be a real number")
        try:
            finite = math.isfinite(eps)
        except OverflowError as exc:
            raise ValueError("eps must be finite and positive") from exc
        if not finite or eps <= 0:
            raise ValueError("eps must be finite and positive")
        core = _core()
        self._eps = float(eps)
        self._cuda = cuda_index is not None
        if self._cuda:
            self._op = core.CudaRMSNorm(weight, self._eps, cuda_index)
            self._weight = weight
        else:
            self._op = core.fused_shield_rmsnorm
            self._weight = _constant(weight) if copy else _widen(weight)

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = _activation(x)
        if self._cuda:
            return self._op(x)
        return self._op(x, self._weight, self._eps)

    __call__ = forward


class NativeRuntime:
    """Verified native arena and prebuilt input bases for numeric layers.

    The operator supplies a trusted arena manifest directly or via an
    enclosing verified bundle. A manifest read from an arbitrary path is not
    an authority. The runtime keeps native basis objects, not the input key.
    The default is CPU FP32 compute. Request ``cuda``/``cuda:N`` explicitly
    to use persistent CUDA parameters for linear and RMSNorm operators.
    Standalone operators still use host NumPy activations. The dedicated
    Qwen2 graph keeps intermediate activations on the device instead.
    """

    __slots__ = ("_manifest", "_arena", "_bases", "_cuda_index")

    def __init__(
        self,
        root: str | os.PathLike[str],
        trusted_manifest: ArenaManifest,
        *,
        key: bytes | None = None,
        device: str = "cpu",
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

        cuda_index = _cuda_index(device)
        core = _core()
        if cuda_index is not None:
            _require_cuda(core, cuda_index)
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
        self._cuda_index = cuda_index

    @classmethod
    def from_manifest(
        cls, root: str | os.PathLike[str], trusted_manifest: ArenaManifest, *,
        key: bytes | None = None, device: str = "cpu",
    ) -> NativeRuntime:
        return cls(root, trusted_manifest, key=key, device=device)

    @classmethod
    def from_bundle(
        cls, bundle: VerifiedBundle, arena_manifest_member: str, *,
        key: bytes | None = None, device: str = "cpu",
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
        return cls(bundle.root, manifest, key=key, device=device)

    @property
    def manifest(self) -> ArenaManifest:
        return self._manifest

    @property
    def device(self) -> str:
        """Backend selected for bound linear and RMSNorm operators."""
        return "cpu" if self._cuda_index is None else f"cuda:{self._cuda_index}"

    def tensor(self, slot: int) -> np.ndarray:
        """Return a read-only host view in the slot's original FP16/FP32 dtype."""
        entry = self._manifest.tensor_entry(slot)
        if entry.basis != "none":
            raise ValueError("cayley-v1 slots must be used as native linear weights")
        return self._arena.tensor(slot)

    def _bind_cuda_qwen2(self, config: dict, slots: set[int], vocab_map: np.ndarray | None = None) -> Any:
        """Bind validated graph slots and their existing bases as one CUDA owner."""
        index = self._cuda_index
        if index is None:
            raise RuntimeError("native Qwen2 CUDA graph requires an explicit CUDA device")
        constructor = getattr(_core(), "CudaQwen2", None)
        if not callable(constructor):
            raise RuntimeError("native Qwen2 CUDA graph was not built; build with SHIELDTORCH_CUDA=1")
        # The Qwen2 binder has already checked these roles/dimensions. Pass the
        # exact arena views, not widened copies, so native upload retains dtype.
        weights = {slot: self._arena.tensor(slot) for slot in sorted(slots)}
        bases = {slot: self._bases[slot] for slot in weights if slot in self._bases}
        if vocab_map is None:
            return constructor(config, weights, index, bases)
        return constructor(config, weights, index, bases, vocab_map)

    def linear(self, weight_slot: int, bias_slot: int | None = None) -> Linear:
        self._manifest.tensor_entry(weight_slot)
        weight = self._arena.tensor(weight_slot)
        bias = self.tensor(bias_slot) if bias_slot is not None else None
        return Linear._from_arena(weight, bias, self._bases.get(weight_slot), self._cuda_index)

    def rmsnorm(self, weight_slot: int, eps: float = 1e-5) -> RMSNorm:
        return RMSNorm._from_arena(self.tensor(weight_slot), eps, self._cuda_index)
