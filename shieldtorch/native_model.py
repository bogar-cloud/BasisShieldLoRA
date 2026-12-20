"""A bounded, Torch-free CPU FP32 causal graph over a verified tensor arena.

The linear profile is a token lookup followed by native Linear/RMSNorm
layers and a vocabulary projection. The same verified entry point also
dispatches the explicit local Qwen2 graph profile. Neither profile loads
arbitrary Hugging Face models, tokenizes text or falls back to Torch.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

from .bundle import VerifiedBundle
from .native_runtime import Linear, NativeRuntime, RMSNorm

if TYPE_CHECKING:
    from .qwen2_engine import Qwen2CausalLM

__all__ = ["NativeCausalLM", "NativeCausalLMOutput", "NativeModelConfigError"]

_PROFILE: Final = "shieldtorch-linear-causal-v1"
_CONFIG_VERSION: Final = 1
_MAX_CONFIG_BYTES: Final = 256 * 1024
_MAX_LAYERS: Final = 128
_MAX_BATCH: Final = 64
_MAX_SEQUENCE: Final = 4096
_MAX_ACTIVATION_ELEMENTS: Final = 16 * 1024 * 1024
_MAX_SLOT: Final = 16383
_CONFIG_FIELDS = frozenset(
    {"schema_version", "architecture", "arena_manifest", "embedding_slot", "layers"}
)
_LINEAR_FIELDS = frozenset({"op", "weight_slot", "bias_slot"})
_RMS_FIELDS = frozenset({"op", "weight_slot", "eps"})


class NativeModelConfigError(ValueError):
    """The operator-supplied graph is unsupported or incompatible."""


@dataclass(frozen=True, slots=True)
class NativeCausalLMOutput:
    logits: np.ndarray


@dataclass(frozen=True, slots=True)
class _LinearSpec:
    weight_slot: int
    bias_slot: int | None


@dataclass(frozen=True, slots=True)
class _RMSSpec:
    weight_slot: int
    eps: float


@dataclass(frozen=True, slots=True)
class _Config:
    arena_manifest: str
    embedding_slot: int
    layers: tuple[_LinearSpec | _RMSSpec, ...]


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise NativeModelConfigError(f"duplicate native model config field: {key!r}")
        result[key] = value
    return result


def _reject_constant(_: str) -> object:
    raise NativeModelConfigError("nonfinite JSON value in native model config")


def _slot(value: object, label: str) -> int:
    if type(value) is not int or not 0 <= value <= _MAX_SLOT:
        raise NativeModelConfigError(f"{label} must be an integer slot in [0, {_MAX_SLOT}]")
    return value


def _eps(value: object) -> float:
    if type(value) not in (int, float):
        raise NativeModelConfigError("RMSNorm eps must be finite and positive")
    try:
        finite = math.isfinite(value)
    except OverflowError as exc:
        raise NativeModelConfigError("RMSNorm eps must be finite and positive") from exc
    if not finite or value <= 0:
        raise NativeModelConfigError("RMSNorm eps must be finite and positive")
    return float(value)


def _parse_config_object(data: bytes) -> dict:
    if type(data) is not bytes or not 0 < len(data) <= _MAX_CONFIG_BYTES:
        raise NativeModelConfigError("native model config is outside the encoded byte limit")
    try:
        doc = json.loads(
            data.decode("utf-8"), object_pairs_hook=_unique_pairs, parse_constant=_reject_constant
        )
    except NativeModelConfigError:
        raise
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise NativeModelConfigError("invalid native model config JSON") from exc
    if type(doc) is not dict:
        raise NativeModelConfigError("native model config must be a JSON object")
    return doc


def _parse_linear_config(doc: dict) -> _Config:
    if type(doc.get("architecture")) is not str or doc["architecture"] != _PROFILE:
        raise NativeModelConfigError(
            f"unsupported architecture; expected {_PROFILE!r}, not a Hub identifier or HF config"
        )
    if set(doc) != _CONFIG_FIELDS:
        raise NativeModelConfigError("native model config fields do not match the supported profile")
    if type(doc["schema_version"]) is not int or doc["schema_version"] != _CONFIG_VERSION:
        raise NativeModelConfigError("unsupported native model schema_version")
    index = doc["arena_manifest"]
    if type(index) is not str or not index or not index.endswith(".json"):
        raise NativeModelConfigError("arena_manifest must be a verified JSON member path")
    layers = doc["layers"]
    if type(layers) is not list or not 0 < len(layers) <= _MAX_LAYERS:
        raise NativeModelConfigError("native layers must be a nonempty bounded list")
    result: list[_LinearSpec | _RMSSpec] = []
    for layer in layers:
        if type(layer) is not dict:
            raise NativeModelConfigError("each native layer must be a JSON object")
        if layer.get("op") == "linear" and set(layer) == _LINEAR_FIELDS:
            result.append(
                _LinearSpec(
                    _slot(layer["weight_slot"], "linear weight_slot"),
                    None if layer["bias_slot"] is None else _slot(layer["bias_slot"], "linear bias_slot"),
                )
            )
        elif layer.get("op") == "rmsnorm" and set(layer) == _RMS_FIELDS:
            result.append(_RMSSpec(_slot(layer["weight_slot"], "RMSNorm weight_slot"), _eps(layer["eps"])))
        else:
            raise NativeModelConfigError("unsupported native layer operation or fields")
    if not isinstance(result[-1], _LinearSpec):
        raise NativeModelConfigError("native graph must end with a linear vocabulary projection")
    return _Config(index, _slot(doc["embedding_slot"], "embedding_slot"), tuple(result))


def _verified_config_bytes(bundle: VerifiedBundle, member: str) -> bytes:
    if type(member) is not str or not member.endswith(".json"):
        raise TypeError("config must be a verified JSON member path")
    path = bundle.path(member)
    entry = next(item for item in bundle.manifest.files if item.path == member)
    if not 0 < entry.exact_byte_size <= _MAX_CONFIG_BYTES:
        raise NativeModelConfigError("native model config is outside the encoded byte limit")
    with path.open("rb") as stream:
        data = stream.read(entry.exact_byte_size + 1)
    if len(data) != entry.exact_byte_size or not hmac.compare_digest(
        hashlib.sha256(data).hexdigest(), entry.sha256
    ):
        raise NativeModelConfigError("native model config does not match the verified bundle member")
    return data


class NativeCausalLM:
    """Verified native causal profile with a deterministic greedy token loop."""

    __slots__ = ("_embedding", "_layers", "_vocab_size", "_max_width")

    def __init__(self, runtime: NativeRuntime, *, embedding_slot: int, layers: tuple[object, ...]) -> None:
        emb = runtime.tensor(embedding_slot)
        if emb.ndim != 2 or not (emb.shape[0] and emb.shape[1]):
            raise NativeModelConfigError("embedding slot must have shape [vocabulary, width]")
        vocab, width = map(int, emb.shape)
        widest = max(vocab, width)
        native_layers: list[Linear | RMSNorm] = []
        for spec in layers:
            if isinstance(spec, _LinearSpec):
                op = runtime.linear(spec.weight_slot, spec.bias_slot)
                if op.in_features != width:
                    raise NativeModelConfigError("native linear input width does not match the prior layer")
                width = op.out_features
                widest = max(widest, width)
                native_layers.append(op)
            elif isinstance(spec, _RMSSpec):
                if runtime.manifest.tensor_entry(spec.weight_slot).shape != (width,):
                    raise NativeModelConfigError("native RMSNorm scale does not match the prior layer width")
                native_layers.append(runtime.rmsnorm(spec.weight_slot, spec.eps))
            else:
                raise NativeModelConfigError("invalid native layer specification")
        if not native_layers or not isinstance(native_layers[-1], Linear) or width != vocab:
            raise NativeModelConfigError("native logits width must match the embedding vocabulary")
        if widest > _MAX_ACTIVATION_ELEMENTS:
            raise NativeModelConfigError("native graph width exceeds the activation limit")
        self._embedding = emb
        self._layers = tuple(native_layers)
        self._vocab_size = vocab
        self._max_width = widest

    @classmethod
    def from_pretrained(
        cls, bundle: VerifiedBundle, *, config: str = "native_config.json",
        key: bytes | None = None, device: str = "cpu",
    ) -> NativeCausalLM | Qwen2CausalLM:
        """Bind the exact operator-verified local profile. No download or HF loader."""
        if not isinstance(bundle, VerifiedBundle):
            raise TypeError("native from_pretrained requires a VerifiedBundle, not a model name or path")
        document = _parse_config_object(_verified_config_bytes(bundle, config))
        from .qwen2_config import QWEN2_PROFILE, load_qwen2

        if document.get("architecture") == QWEN2_PROFILE:
            return load_qwen2(bundle, document, key=key, device=device)
        spec = _parse_linear_config(document)
        if type(device) is not str or device != "cpu":
            raise NativeModelConfigError("the native linear profile supports device='cpu' only")
        runtime = NativeRuntime.from_bundle(bundle, spec.arena_manifest, key=key)
        return cls(runtime, embedding_slot=spec.embedding_slot, layers=spec.layers)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def _checked_ids(self, input_ids: np.ndarray) -> np.ndarray:
        if not isinstance(input_ids, np.ndarray) or input_ids.dtype != np.dtype(np.int64):
            raise TypeError("input_ids must be a native-endian int64 NumPy ndarray")
        if (
            input_ids.ndim != 2 or not 0 < input_ids.shape[0] <= _MAX_BATCH
            or not 0 < input_ids.shape[1] <= _MAX_SEQUENCE
        ):
            raise ValueError(f"input_ids must have shape [1..{_MAX_BATCH}, 1..{_MAX_SEQUENCE}]")
        if int(input_ids.min()) < 0 or int(input_ids.max()) >= self._vocab_size:
            raise ValueError("input_ids contain an ID outside the model vocabulary")
        return input_ids

    def _run(self, ids: np.ndarray) -> np.ndarray:
        if ids.size > _MAX_ACTIVATION_ELEMENTS // self._max_width:
            raise ValueError("input and native graph exceed the activation element limit")
        state = self._embedding[ids]
        for layer in self._layers:
            state = layer(state)
        if not bool(np.isfinite(state).all()):
            raise ValueError("native graph returned nonfinite logits")
        return state

    def forward(self, input_ids: np.ndarray) -> NativeCausalLMOutput:
        """Return CPU FP32 logits of shape [batch, sequence, vocabulary]."""
        return NativeCausalLMOutput(self._run(self._checked_ids(input_ids)))

    __call__ = forward

    def generate(
        self, input_ids: np.ndarray, *, max_new_tokens: int = 1, do_sample: bool = False,
    ) -> np.ndarray:
        """Append exactly max_new_tokens greedy IDs, without sampling or EOS."""
        if type(do_sample) is not bool or do_sample:
            raise ValueError("native generation supports do_sample=False only")
        if type(max_new_tokens) is not int or not 0 <= max_new_tokens <= _MAX_SEQUENCE:
            raise ValueError(f"max_new_tokens must be an integer in [0, {_MAX_SEQUENCE}]")
        ids = self._checked_ids(input_ids)
        batch, length = ids.shape
        if length + max_new_tokens > _MAX_SEQUENCE:
            raise ValueError("input and generated sequence exceeds the native limit")
        result = np.empty((batch, length + max_new_tokens), dtype=np.int64)
        result[:, :length] = ids
        for pos in range(length, length + max_new_tokens):
            logits = self._run(result[:, pos - 1 : pos])
            result[:, pos] = np.argmax(logits[:, 0, :], axis=-1)
        return result
