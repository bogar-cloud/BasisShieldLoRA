"""Pack a trusted local Hugging Face Qwen2 snapshot for native inference.

The packer never downloads or executes model code, and does not import PyTorch
or Transformers. Install the `pack` extra for NumPy, Safetensors and BF16 input
support. Only the supported full-attention, unscaled-RoPE Qwen2 profile is
accepted. The resulting byte manifest is an inventory, not a signature.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import stat
import sys
import tempfile
from collections.abc import Iterable, Sequence
from math import prod
from pathlib import Path

from .manifest import BundleEntry, BundleManifest
from .pack_weights import (
    _SHA256,
    WeightPackingError,
    _native_packer,
    _pack_prepared,
    _prepare_request,
    _read_private_key,
)
from .qwen2_config import QWEN2_PROFILE, QWEN2_VOCAB_LAYOUT, validate_qwen2_arena, validate_qwen2_config

ARENA_FILE = "weights.shield"
ARENA_MANIFEST = "arena.json"
NATIVE_CONFIG = "native_config.json"
BUNDLE_MANIFEST = "bundle_manifest.json"
BUNDLE_MEMBERS = (ARENA_MANIFEST, NATIVE_CONFIG, ARENA_FILE)
_EMBED = "model.embed_tokens.weight"
_HEAD = "lm_head.weight"
_NORM = "model.norm.weight"
_DIMENSIONS = (
    "vocab_size", "hidden_size", "intermediate_size", "num_attention_heads",
    "num_key_value_heads", "max_position_embeddings",
)
_ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
_MLP = ("gate_proj", "up_proj", "down_proj")
_MAX_JSON = 4 * 1024**2
_MAX_TENSORS = 16_384
_MAX_SHARDS = 512
_MAX_ARENA_BYTES = 16 * 1024**3
_SHARD_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,239}\.safetensors")
_BLOB_NAME = re.compile(r"(?:[a-f0-9]{40}|[a-f0-9]{64})")


def _member(root: Path, name: str) -> Path:
    path = root / name
    info = path.lstat()
    if stat.S_ISREG(info.st_mode):
        return path
    if (
        stat.S_ISLNK(info.st_mode) and root.parent.name == "snapshots"
        and root.parent.parent.name.startswith("models--")
    ):
        # HF cache snapshots may link directly to their own repository's
        # content-addressed blobs. Never accept arbitrary linked source files.
        target = path.resolve(strict=True)
        blobs = root.parent.parent / "blobs"
        if (
            target.parent == blobs and _BLOB_NAME.fullmatch(target.name)
            and stat.S_ISDIR(blobs.lstat().st_mode)
            and stat.S_ISREG(target.lstat().st_mode)
        ):
            return target
    raise WeightPackingError(f"{name!r} must be a regular input or a supported HF cache blob link")


def _optional_member(root: Path, name: str) -> Path | None:
    try:
        (root / name).lstat()
    except FileNotFoundError:
        return None
    return _member(root, name)


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise WeightPackingError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _nonfinite(literal: str) -> None:
    raise WeightPackingError(f"nonfinite JSON value {literal!r}")


def _read_json(path: Path, label: str) -> dict:
    with path.open("rb") as stream:
        raw = stream.read(_MAX_JSON + 1)
    if not raw or len(raw) > _MAX_JSON:
        raise WeightPackingError(f"{label} must be nonempty and at most {_MAX_JSON} bytes")
    try:
        document = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_pairs, parse_constant=_nonfinite)
    except WeightPackingError:
        raise
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise WeightPackingError(f"invalid UTF-8 JSON in {label}") from exc
    if type(document) is not dict:
        raise WeightPackingError(f"{label} must be a JSON object")
    return document


def _config(root: Path) -> tuple[dict, int, bool, bool | None]:
    config = _read_json(_member(root, "config.json"), "config.json")
    if config.get("model_type") != "qwen2" or config.get("architectures", ["Qwen2ForCausalLM"]) != ["Qwen2ForCausalLM"]:
        raise WeightPackingError("only the Qwen2ForCausalLM model_type=qwen2 profile is supported")
    if config.get("hidden_act", "silu") != "silu":
        raise WeightPackingError("Qwen2 native requires SwiGLU (hidden_act=silu)")
    if config.get("rope_scaling") is not None or config.get("use_mrope", False) is not False:
        raise WeightPackingError("scaled or nonstandard RoPE is not supported")
    theta = config.get("rope_theta", 10_000.0)
    rope = config.get("rope_parameters")
    if rope is not None:
        # Recent Transformers versions use this spelling for unscaled RoPE.
        if (
            type(rope) is not dict or set(rope) != {"rope_type", "rope_theta"}
            or rope["rope_type"] != "default"
        ):
            raise WeightPackingError("scaled or nonstandard RoPE is not supported")
        if "rope_theta" in config and rope["rope_theta"] != theta:
            raise WeightPackingError("top-level and nested RoPE theta values disagree")
        theta = rope["rope_theta"]
    if config.get("use_sliding_window", False) is not False:
        raise WeightPackingError("sliding-window attention is not supported")
    if (
        config.get("quantization_config") is not None or config.get("compression_config") is not None
        or config.get("auto_map") is not None or config.get("mlp_bias", False) is not False
    ):
        raise WeightPackingError("quantized, compressed, custom-code or biased MLP configs are not supported")

    count = config.get("num_hidden_layers")
    if type(count) is not int or not 1 <= count <= 128:
        raise WeightPackingError("num_hidden_layers must be an integer in [1, 128]")
    layer_types = config.get("layer_types")
    if layer_types is not None and layer_types != ["full_attention"] * count:
        raise WeightPackingError("all Qwen2 layers must use full-attention")
    tied = config.get("tie_word_embeddings", False)
    bias = config.get("attention_bias")
    if type(tied) is not bool or ("attention_bias" in config and type(bias) is not bool):
        raise WeightPackingError("tie_word_embeddings and attention_bias must be booleans")

    dimensions = {name: config.get(name) for name in _DIMENSIONS}
    if "num_key_value_heads" in config and dimensions["num_key_value_heads"] is None:
        dimensions["num_key_value_heads"] = dimensions["num_attention_heads"]
    base = {
        "schema_version": 1, "architecture": QWEN2_PROFILE, "arena_manifest": ARENA_MANIFEST,
        **dimensions,
        "rope_theta": theta,
        "rms_norm_eps": config.get("rms_norm_eps", 1e-6),
    }
    if "eos_token_id" in config:
        base["eos_token_id"] = config["eos_token_id"]
    generation_file = _optional_member(root, "generation_config.json")
    if generation_file is not None:
        generation = _read_json(generation_file, "generation_config.json")
        # These are only stop IDs. Sampling settings are intentionally not
        # imported into the deterministic greedy native runtime.
        if "eos_token_id" in generation:
            base["eos_token_id"] = generation["eos_token_id"]

    # Reuse the same geometry and EOS checks as the loader before opening any
    # large weight inputs. Dummy slots never leave this validation call.
    dummy_layer = {
        "input_norm": 0, "post_attention_norm": 0,
        **{name: {"weight_slot": 0, "bias_slot": None} for name in _ATTN + _MLP},
    }
    checked = validate_qwen2_config(
        {**base, "embedding_slot": 0, "norm_slot": 0, "lm_head_slot": 0, "layers": [dummy_layer]}
    )
    if "head_dim" in config:
        value = config["head_dim"]
        if type(value) is not int or value != checked["hidden_size"] // checked["num_attention_heads"]:
            raise WeightPackingError("explicit head_dim must match the supported head layout")
    return base, count, tied, bias


def _shard_plan(root: Path) -> tuple[list[tuple[Path, set[str] | None]], int | None]:
    single = _optional_member(root, "model.safetensors")
    index = _optional_member(root, "model.safetensors.index.json")
    if single is not None:
        if index is not None:
            raise WeightPackingError("snapshot contains both a single weight file and a shard index")
        return [(single, None)], None
    if index is None:
        raise FileNotFoundError("Qwen2 snapshot requires model.safetensors or model.safetensors.index.json")
    doc = _read_json(index, "model.safetensors.index.json")
    weights = doc.get("weight_map")
    if type(weights) is not dict or not 0 < len(weights) <= _MAX_TENSORS:
        raise WeightPackingError("shard index weight_map must be a nonempty bounded object")
    metadata = doc.get("metadata", {})
    if type(metadata) is not dict:
        raise WeightPackingError("shard index metadata must be an object")
    total_size = metadata.get("total_size")
    if "total_size" in metadata and (type(total_size) is not int or total_size <= 0):
        raise WeightPackingError("shard index metadata.total_size must be a positive integer")
    owners: dict[str, set[str]] = {}
    for tensor_name, filename in weights.items():
        if not tensor_name or type(filename) is not str or not _SHARD_NAME.fullmatch(filename):
            raise WeightPackingError("shard index must map tensor names to local .safetensors filenames")
        owners.setdefault(filename, set()).add(tensor_name)
        if len(owners) > _MAX_SHARDS:
            raise WeightPackingError("shard index names too many files")
    return [(_member(root, name), owners[name]) for name in sorted(owners)], total_size


def _load_state(root: Path, *, dtype: str) -> dict:
    plan, claimed_size = _shard_plan(root)
    try:
        from safetensors import SafetensorError, safe_open
    except ImportError as exc:
        raise WeightPackingError("install the pack extra to read Safetensors weights") from exc
    # Safetensors NumPy needs the maintained BF16 dtype registered. Plain FP16
    # and FP32 remain usable without it; no fallback to PyTorch or pickle.
    try:
        import ml_dtypes  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "ml_dtypes":
            raise

    state = {}
    source_bytes = packed_bytes = 0
    item_size = 2 if dtype == "float16" else 4
    for path, expected in plan:
        try:
            with safe_open(str(path), framework="np") as shard:
                names = set(shard.keys())
                if expected is not None and names != expected:
                    raise WeightPackingError("shard contents do not match tensor ownership in the weight index")
                if names.intersection(state):
                    raise WeightPackingError("duplicate tensor across Safetensors shards")
                if not 0 < len(state) + len(names) <= _MAX_TENSORS:
                    raise WeightPackingError("snapshot has an empty or oversized tensor inventory")
                for name in sorted(names):
                    source_tensor = shard.get_slice(name)
                    shape = source_tensor.get_shape()
                    source_dtype = source_tensor.get_dtype()
                    if source_dtype not in {"F16", "BF16", "F32"}:
                        raise WeightPackingError(f"tensor {name!r} is not FP16, BF16 or FP32")
                    elements = prod(shape)
                    source_bytes += elements * (4 if source_dtype == "F32" else 2)
                    packed_bytes += elements * item_size
                    if min(shape, default=0) <= 0 or packed_bytes > _MAX_ARENA_BYTES:
                        raise WeightPackingError("tensor is empty or packed arena would exceed 16 GiB")
                    state[name] = shard.get_tensor(name)
        except SafetensorError as exc:
            raise WeightPackingError(f"invalid Safetensors input {path.name!r}") from exc
        except TypeError as exc:
            if "bfloat16" not in str(exc):
                raise
            raise WeightPackingError("install ml-dtypes to pack BF16 Safetensors without PyTorch") from exc
    if claimed_size is not None and claimed_size != source_bytes:
        raise WeightPackingError("shard index metadata.total_size does not match the stored tensors")
    return state


def _graph(base: dict, count: int, tied: bool, bias: bool | None, state: dict) -> tuple[dict, set[str]]:
    import numpy as np

    h, m, v = base["hidden_size"], base["intermediate_size"], base["vocab_size"]
    kv = base["num_key_value_heads"] * (h // base["num_attention_heads"])
    shapes = {_EMBED: (v, h), _NORM: (h,)}
    if not tied or _HEAD in state:
        shapes[_HEAD] = (v, h)

    layer_names = []
    bias_shapes = {}
    eligible = set() if tied else {_HEAD}
    for i in range(count):
        prefix = f"model.layers.{i}"
        layer = {
            "input_norm": f"{prefix}.input_layernorm.weight",
            "post_attention_norm": f"{prefix}.post_attention_layernorm.weight",
        }
        shapes.update({name: (h,) for name in layer.values()})
        for name, shape in zip(_ATTN + _MLP, ((h, h), (kv, h), (kv, h), (h, h), (m, h), (m, h), (h, m)), strict=True):
            group = "self_attn" if name in _ATTN else "mlp"
            tensor = f"{prefix}.{group}.{name}"
            weight = f"{tensor}.weight"
            shapes[weight] = shape
            eligible.add(weight)
            bias_name = None
            if name in _ATTN[:3]:
                bias_name = f"{tensor}.bias"
                bias_shapes[bias_name] = (shape[0],)
            layer[name] = (weight, bias_name)
        layer_names.append(layer)
    actual_biases = set(bias_shapes).intersection(state)
    if bias is None:
        bias = bool(actual_biases)
    if bias:
        shapes.update(bias_shapes)
    missing = set(shapes).difference(state)
    if missing:
        raise WeightPackingError(f"missing required Qwen2 tensor {min(missing)!r}")
    unexpected = set(state).difference(shapes)
    if unexpected:
        raise WeightPackingError(f"unexpected tensor in the supported Qwen2 profile: {min(unexpected)!r}")
    for name, expected in shapes.items():
        if state[name].shape != expected:
            raise WeightPackingError(f"Qwen2 tensor {name!r} must have shape {expected}, got {state[name].shape}")
    if tied and _HEAD in state:
        if not np.array_equal(state[_HEAD], state[_EMBED]):
            raise WeightPackingError("tied LM head differs from the embedding weights")
        del state[_HEAD]

    slots = {name: index for index, name in enumerate(sorted(state))}
    layers = [
        {
            "input_norm": slots[layer["input_norm"]],
            "post_attention_norm": slots[layer["post_attention_norm"]],
            **{
                name: {"weight_slot": slots[layer[name][0]], "bias_slot": slots.get(layer[name][1])}
                for name in _ATTN + _MLP
            },
        }
        for layer in layer_names
    ]
    graph = validate_qwen2_config({
        **base, "embedding_slot": slots[_EMBED], "norm_slot": slots[_NORM],
        "lm_head_slot": slots[_EMBED if tied else _HEAD], "layers": layers,
    })
    return graph, eligible


def _output_path(value: str | os.PathLike[str]) -> Path:
    given = Path(value)
    output = given.parent.resolve(strict=True) / given.name
    try:
        output.lstat()
    except FileNotFoundError:
        return output
    raise FileExistsError(f"refusing to overwrite Qwen2 bundle directory: {output}")


def _write(path: Path, data: bytes) -> BundleEntry:
    with path.open("xb") as stream:
        stream.write(data)
    return BundleEntry(path.name, len(data), hashlib.sha256(data).hexdigest())


def _publish(stage: Path, output: Path) -> None:
    output.mkdir(mode=0o700, exist_ok=False)
    published = []
    try:
        # Publish the bundle manifest last. Never replace an existing path.
        for name in (*BUNDLE_MEMBERS, BUNDLE_MANIFEST):
            src, dst = stage / name, output / name
            os.link(src, dst)
            published.append((src, dst))
    except BaseException:
        for src, dst in reversed(published):
            try:
                if os.path.samestat(src.lstat(), dst.lstat()):
                    dst.unlink()
            except OSError:
                pass
        try:
            output.rmdir()
        except OSError:
            pass
        raise


def _vocab_request(
    key_file: str | os.PathLike[str] | None, source_digest_hex: str | None,
) -> tuple[bytes, str] | None:
    if key_file is None and source_digest_hex is None:
        return None
    if key_file is None or type(source_digest_hex) is not str or not _SHA256.fullmatch(source_digest_hex):
        raise WeightPackingError("vocabulary layout needs a private key file and a lowercase pre-pack SHA-256")
    if os.name != "posix":
        raise WeightPackingError("vocabulary key-file packing requires POSIX file permissions")
    return _read_private_key(key_file, label="vocabulary key"), source_digest_hex


def _permute_vocab_rows(state: dict, graph: dict, key: bytes, source_digest_hex: str) -> dict:
    """Reindex only the embedding and untied output weight on the physical row axis."""
    import numpy as np

    native = _native_packer()
    vocab_size = graph["vocab_size"]
    try:
        permutation = native._qwen2_vocab_permutation
        key_tag = native._qwen2_vocab_key_tag
    except AttributeError as exc:
        raise WeightPackingError("rebuild the native ShieldTorch extension for the vocabulary layout") from exc
    logical_to_physical = permutation(vocab_size, key, source_digest_hex)
    for name in (_EMBED, _HEAD):
        if name in state:
            rows = np.empty_like(state[name], order="C")
            rows[logical_to_physical] = state[name]
            state[name] = rows
    return validate_qwen2_config({
        **graph,
        "vocab_layout": {
            "algorithm": QWEN2_VOCAB_LAYOUT,
            "source_manifest_sha256": source_digest_hex,
            "key_tag": key_tag(vocab_size, key, source_digest_hex),
        },
    })


def pack_qwen2(
    snapshot: str | os.PathLike[str],
    output: str | os.PathLike[str],
    *,
    dtype: str = "float16",
    linear_names: Iterable[str] = (),
    basis_key_file: str | os.PathLike[str] | None = None,
    source_digest_hex: str | None = None,
    vocab_key_file: str | os.PathLike[str] | None = None,
    vocab_source_digest_hex: str | None = None,
) -> Path:
    """Pack a local Qwen2 snapshot and return the new bundle manifest path.

    The output directory must not exist, and its parent must exist. Projection
    bases are optional and applied only to explicitly selected eligible weights
    using a caller-provided trusted input-manifest digest, never the output digest.
    Tokenizers are not loaded, rewritten or copied by the native weights packer.
    The optional vocabulary layout reorders embedding and LM head rows, but
    leaves tokenizer and stop IDs unchanged. It is not encryption. If both
    layouts are enabled, packing and loading use one shared operator key.
    """
    if type(dtype) is not str or dtype not in {"float16", "float32"}:
        raise WeightPackingError("Qwen2 storage dtype must be 'float16' or 'float32'")
    if isinstance(linear_names, (str, bytes)):
        raise WeightPackingError("linear_names must be a collection of tensor names")
    selection = tuple(linear_names)
    vocab_request = _vocab_request(vocab_key_file, vocab_source_digest_hex)
    root = Path(snapshot).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    destination = _output_path(output)
    base, count, tied, bias = _config(root)
    state = _load_state(root, dtype=dtype)
    graph, eligible = _graph(base, count, tied, bias, state)
    for name in selection:
        if type(name) is not str or name not in eligible:
            raise WeightPackingError(f"basis conversion is not supported for Qwen2 tensor {name!r}")

    with tempfile.TemporaryDirectory(prefix=".shieldtorch-qwen2-", dir=destination.parent) as tmp:
        stage = Path(tmp)
        prepared = _prepare_request(
            stage / ARENA_FILE, stage / ARENA_MANIFEST, linear_names=selection,
            basis_key_file=basis_key_file, source_digest_hex=source_digest_hex, dtype=dtype,
        )
        if vocab_request is not None:
            vocab_key, vocab_digest = vocab_request
            basis_key = prepared[3]
            if basis_key is not None and not hmac.compare_digest(basis_key, vocab_key):
                raise WeightPackingError("vocabulary and projection basis layouts require the same operator key")
            graph = _permute_vocab_rows(state, graph, vocab_key, vocab_digest)
        arena = _pack_prepared(state, None, *prepared, source_digest_hex, dtype)
        validate_qwen2_arena(graph, arena)
        graph_data = (json.dumps(graph, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
        graph_entry = _write(stage / NATIVE_CONFIG, graph_data)
        metadata = (stage / ARENA_MANIFEST).read_bytes()
        bundle = BundleManifest((
            BundleEntry(ARENA_MANIFEST, len(metadata), hashlib.sha256(metadata).hexdigest()),
            graph_entry,
            BundleEntry(ARENA_FILE, arena.exact_byte_size, arena.sha256),
        ))
        _write(stage / BUNDLE_MANIFEST, bundle.to_bytes())
        _publish(stage, destination)
    return destination / BUNDLE_MANIFEST


def main(argv: Sequence[str] | None = None, *, prog: str | None = None) -> int:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("snapshot", type=Path, help="trusted local Qwen2 Hugging Face snapshot directory")
    parser.add_argument("--output", required=True, type=Path, help="new directory for the native bundle")
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16", help="arena storage dtype (default: float16)")
    parser.add_argument("--linear", action="append", default=[], metavar="TENSOR", help="eligible Qwen2 projection for optional basis conversion; repeat as needed")
    parser.add_argument("--basis-key-file", type=Path, help="private raw basis key file (mode 0600)")
    parser.add_argument("--basis-source-sha256", metavar="HEX", help="trusted pre-pack manifest SHA-256")
    parser.add_argument("--vocab-key-file", type=Path, help="private raw vocabulary-layout key file (mode 0600)")
    parser.add_argument(
        "--vocab-source-sha256", metavar="HEX",
        help="trusted pre-pack manifest SHA-256 for the vocabulary layout (not the output digest)",
    )
    args = parser.parse_args(argv)
    try:
        result = pack_qwen2(
            args.snapshot, args.output, dtype=args.dtype, linear_names=args.linear,
            basis_key_file=args.basis_key_file, source_digest_hex=args.basis_source_sha256,
            vocab_key_file=args.vocab_key_file, vocab_source_digest_hex=args.vocab_source_sha256,
        )
    except (OSError, ValueError, TypeError, RuntimeError, ImportError) as exc:
        print(f"shieldtorch Qwen2 packing failed: {exc}", file=sys.stderr)
        return 2
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
