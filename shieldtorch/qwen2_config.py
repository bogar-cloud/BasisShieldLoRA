"""Checked schema for the local native Qwen2 graph, without Torch or HF loading."""

from __future__ import annotations

import hmac
import re
from pathlib import PurePosixPath
from typing import Final

from .arena import ArenaManifest
from .bundle import VerifiedBundle
from .native_model import NativeModelConfigError, _parse_config_object, _slot
from .native_runtime import NativeRuntime

QWEN2_PROFILE: Final = "shieldtorch-qwen2-causal-v1"
QWEN2_VOCAB_LAYOUT: Final = "hmac-sha256-fisher-yates-v1"
_CONFIG_VERSION: Final = 1
_MAX_WIDTH: Final = 131_072
_MAX_VOCAB: Final = 1_048_576
_MAX_HEADS: Final = 1024
_MAX_POSITIONS: Final = 262_144
_MAX_LAYERS: Final = 128
_MAX_EOS_IDS: Final = 128
_PROJECTIONS = (
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
)
_LAYER_FIELDS = frozenset({"input_norm", "post_attention_norm", *_PROJECTIONS})
_PROJECTION_FIELDS = frozenset({"weight_slot", "bias_slot"})
_REQUIRED_FIELDS = frozenset(
    {
        "schema_version", "architecture", "arena_manifest", "vocab_size",
        "hidden_size", "intermediate_size", "num_attention_heads",
        "num_key_value_heads", "max_position_embeddings", "rope_theta",
        "rms_norm_eps", "embedding_slot", "norm_slot", "lm_head_slot", "layers",
    }
)
_OPTIONAL_FIELDS = frozenset({"eos_token_id", "vocab_layout"})
_VOCAB_LAYOUT_FIELDS = frozenset({"algorithm", "source_manifest_sha256", "key_tag"})
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _size(value: object, label: str, maximum: int) -> int:
    if type(value) is not int or not 1 <= value <= maximum:
        raise NativeModelConfigError(f"{label} must be an integer in [1, {maximum}]")
    return value


def _positive(value: object, label: str) -> float:
    # JSON's nonstandard NaN/Infinity and overflowed literals are not accepted.
    if type(value) not in (int, float):
        raise NativeModelConfigError(f"{label} must be finite and positive")
    try:
        converted = float(value)
    except OverflowError as exc:
        raise NativeModelConfigError(f"{label} must be finite and positive") from exc
    if not 0.0 < converted < float("inf"):
        raise NativeModelConfigError(f"{label} must be finite and positive")
    return converted


def _json_member(value: object) -> str:
    if (
        type(value) is not str or not value.endswith(".json") or len(value) > 4096
        or not value.isprintable() or "\\" in value or ":" in value
    ):
        raise NativeModelConfigError("arena_manifest must be a verified relative JSON member path")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != value:
        raise NativeModelConfigError("arena_manifest must be a verified relative JSON member path")
    return value


def _eos(value: object, vocab_size: int) -> int | list[int] | None:
    if value is None:
        return None
    if type(value) is int and 0 <= value < vocab_size:
        return value
    if (
        type(value) is list and 0 < len(value) <= _MAX_EOS_IDS
        and all(type(token) is int and 0 <= token < vocab_size for token in value)
        and len(set(value)) == len(value)
    ):
        return list(value)
    raise NativeModelConfigError("eos_token_id must be null, a vocabulary token ID, or distinct token IDs")


def _vocab_layout(value: object) -> dict[str, str]:
    if type(value) is not dict or set(value) != _VOCAB_LAYOUT_FIELDS:
        raise NativeModelConfigError("vocab_layout must have algorithm, source_manifest_sha256 and key_tag")
    if type(value["algorithm"]) is not str or value["algorithm"] != QWEN2_VOCAB_LAYOUT:
        raise NativeModelConfigError(f"unsupported vocab_layout algorithm; expected {QWEN2_VOCAB_LAYOUT!r}")
    for field in ("source_manifest_sha256", "key_tag"):
        if type(value[field]) is not str or _SHA256.fullmatch(value[field]) is None:
            raise NativeModelConfigError(f"vocab_layout.{field} must be 64 lowercase hexadecimal characters")
    return dict(value)


def validate_qwen2_config(document: object) -> dict:
    """Return a checked, independent graph descriptor; do not touch files."""
    if type(document) is not dict:
        raise NativeModelConfigError("Qwen2 config must be a JSON object")
    if type(document.get("architecture")) is not str or document["architecture"] != QWEN2_PROFILE:
        raise NativeModelConfigError(f"unsupported Qwen2 architecture; expected {QWEN2_PROFILE!r}")
    fields = set(document)
    if not _REQUIRED_FIELDS <= fields <= _REQUIRED_FIELDS | _OPTIONAL_FIELDS:
        raise NativeModelConfigError("Qwen2 config fields do not match the supported profile")
    if type(document["schema_version"]) is not int or document["schema_version"] != _CONFIG_VERSION:
        raise NativeModelConfigError("unsupported Qwen2 schema_version")

    vocab = _size(document["vocab_size"], "vocab_size", _MAX_VOCAB)
    hidden = _size(document["hidden_size"], "hidden_size", _MAX_WIDTH)
    intermediate = _size(document["intermediate_size"], "intermediate_size", _MAX_WIDTH)
    heads = _size(document["num_attention_heads"], "num_attention_heads", _MAX_HEADS)
    kv_heads = _size(document["num_key_value_heads"], "num_key_value_heads", _MAX_HEADS)
    if hidden % heads or (hidden // heads) % 2:
        raise NativeModelConfigError("hidden_size must split into equal attention heads with an even head dimension")
    if heads % kv_heads:
        raise NativeModelConfigError("num_attention_heads must be divisible by num_key_value_heads")
    positions = _size(document["max_position_embeddings"], "max_position_embeddings", _MAX_POSITIONS)

    raw_layers = document["layers"]
    if type(raw_layers) is not list or not 0 < len(raw_layers) <= _MAX_LAYERS:
        raise NativeModelConfigError("Qwen2 layers must be a nonempty bounded list")
    layers = []
    for index, layer in enumerate(raw_layers):
        label = f"layers[{index}]"
        if type(layer) is not dict or set(layer) != _LAYER_FIELDS:
            raise NativeModelConfigError(f"{label} does not match the Qwen2 layer fields")
        out = {name: _slot(layer[name], f"{label}.{name}") for name in ("input_norm", "post_attention_norm")}
        for name in _PROJECTIONS:
            proj = layer[name]
            proj_label = f"{label}.{name}"
            if type(proj) is not dict or set(proj) != _PROJECTION_FIELDS:
                raise NativeModelConfigError(f"{proj_label} must specify weight_slot and nullable bias_slot")
            out[name] = {
                "weight_slot": _slot(proj["weight_slot"], f"{proj_label}.weight_slot"),
                "bias_slot": (
                    None if proj["bias_slot"] is None
                    else _slot(proj["bias_slot"], f"{proj_label}.bias_slot")
                ),
            }
        layers.append(out)

    config = {
        "schema_version": _CONFIG_VERSION,
        "architecture": QWEN2_PROFILE,
        "arena_manifest": _json_member(document["arena_manifest"]),
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "max_position_embeddings": positions,
        "rope_theta": _positive(document["rope_theta"], "rope_theta"),
        "rms_norm_eps": _positive(document["rms_norm_eps"], "rms_norm_eps"),
        **{name: _slot(document[name], name) for name in ("embedding_slot", "norm_slot", "lm_head_slot")},
        "layers": layers,
    }
    if "eos_token_id" in document:
        config["eos_token_id"] = _eos(document["eos_token_id"], vocab)
    if "vocab_layout" in document:
        config["vocab_layout"] = _vocab_layout(document["vocab_layout"])
    return config


def parse_qwen2_config(data: bytes) -> dict:
    """Parse bounded, duplicate-free UTF-8 JSON with the exact native Qwen2 schema."""
    return validate_qwen2_config(_parse_config_object(data))


def validate_qwen2_arena(config: dict, manifest: ArenaManifest) -> None:
    """Check all tensor dimensions and roles before creating any model operators."""
    hidden, intermediate = config["hidden_size"], config["intermediate_size"]
    vocab = config["vocab_size"]
    kv_width = config["num_key_value_heads"] * (hidden // config["num_attention_heads"])

    def entry(slot: int, shape: tuple[int, ...], label: str, *, basis: bool = False) -> None:
        if slot >= len(manifest.tensors):
            raise NativeModelConfigError(f"{label} references a missing tensor slot {slot}")
        tensor = manifest.tensor_entry(slot)
        if tensor.shape != shape:
            raise NativeModelConfigError(f"{label} must have shape {shape}, got {tensor.shape}")
        if not basis and tensor.basis != "none":
            raise NativeModelConfigError(f"{label} must use a plain tensor slot")

    entry(config["embedding_slot"], (vocab, hidden), "embedding_slot")
    entry(config["norm_slot"], (hidden,), "norm_slot")
    entry(config["lm_head_slot"], (vocab, hidden), "lm_head_slot", basis=True)
    projection_shapes = {
        "q_proj": (hidden, hidden), "k_proj": (kv_width, hidden), "v_proj": (kv_width, hidden),
        "o_proj": (hidden, hidden), "gate_proj": (intermediate, hidden),
        "up_proj": (intermediate, hidden), "down_proj": (hidden, intermediate),
    }
    for i, layer in enumerate(config["layers"]):
        prefix = f"layers[{i}]"
        for name in ("input_norm", "post_attention_norm"):
            entry(layer[name], (hidden,), f"{prefix}.{name}")
        for name, shape in projection_shapes.items():
            proj = layer[name]
            entry(proj["weight_slot"], shape, f"{prefix}.{name}.weight_slot", basis=True)
            if proj["bias_slot"] is not None:
                entry(proj["bias_slot"], (shape[0],), f"{prefix}.{name}.bias_slot")


def load_qwen2(
    bundle: VerifiedBundle, document: dict, *, key: bytes | None, device: str
):
    """Create the Qwen2 engine from an already verified local bundle."""
    config = validate_qwen2_config(document)
    vocab_map = None
    if (layout := config.get("vocab_layout")) is not None:
        if key is None:
            raise NativeModelConfigError("vocab_layout requires an explicit operator key")
        if type(key) is not bytes:
            raise TypeError("key must be bytes")
        if not 32 <= len(key) <= 4096:
            raise NativeModelConfigError("key must contain 32 to 4096 bytes")
        from . import _core

        args = (config["vocab_size"], key, layout["source_manifest_sha256"])
        try:
            derive_tag = _core._qwen2_vocab_key_tag
            derive_map = _core._qwen2_vocab_permutation
        except AttributeError as exc:
            raise NativeModelConfigError("rebuild the native ShieldTorch extension for vocab_layout") from exc
        if not hmac.compare_digest(derive_tag(*args), layout["key_tag"]):
            raise NativeModelConfigError("vocab_layout key does not match the verified metadata")
        vocab_map = derive_map(*args)
    runtime = NativeRuntime.from_bundle(bundle, config["arena_manifest"], key=key, device=device)
    validate_qwen2_arena(config, runtime.manifest)
    from .qwen2_engine import Qwen2CausalLM

    return Qwen2CausalLM(runtime, config, _vocab_map=vocab_map)
