"""Offline packer checks independent of Torch/Transformers and model downloads."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

if os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
    import numpy as np
    import safetensors.numpy as st
else:
    np = pytest.importorskip("numpy")
    st = pytest.importorskip("safetensors.numpy")

from shieldtorch.arena import ArenaManifest
from shieldtorch.manifest import BundleManifest
from shieldtorch.pack_qwen2 import pack_qwen2
from shieldtorch.pack_weights import WeightPackingError

_CONFIG = {
    "architectures": ["Qwen2ForCausalLM"],
    "model_type": "qwen2",
    "vocab_size": 8,
    "hidden_size": 4,
    "intermediate_size": 8,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "num_hidden_layers": 1,
    "max_position_embeddings": 32,
    "eos_token_id": 5,
}


def _json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def _make_snapshot(root: Path, *, config: dict | None = None, weights: bool = True) -> dict:
    root.mkdir(exist_ok=True, parents=True)
    _json(root / "config.json", {**_CONFIG, **(config or {})})
    p = "model.layers.0"
    shapes = {
        "model.embed_tokens.weight": (8, 4), "lm_head.weight": (8, 4), "model.norm.weight": (4,),
        f"{p}.input_layernorm.weight": (4,), f"{p}.post_attention_layernorm.weight": (4,),
        f"{p}.self_attn.q_proj.weight": (4, 4), f"{p}.self_attn.k_proj.weight": (2, 4),
        f"{p}.self_attn.v_proj.weight": (2, 4), f"{p}.self_attn.o_proj.weight": (4, 4),
        f"{p}.self_attn.q_proj.bias": (4,), f"{p}.self_attn.k_proj.bias": (2,),
        f"{p}.self_attn.v_proj.bias": (2,), f"{p}.mlp.gate_proj.weight": (8, 4),
        f"{p}.mlp.up_proj.weight": (8, 4), f"{p}.mlp.down_proj.weight": (4, 8),
    }
    state = {
        name: np.full(shape, (i + 1) / 32.0, np.float32)
        for i, (name, shape) in enumerate(shapes.items())
    }
    if config and config.get("tie_word_embeddings") is True:
        del state["lm_head.weight"]
    if weights:
        st.save_file(state, root / "model.safetensors")
    return state


def _require_core() -> None:
    try:
        from shieldtorch import _core  # noqa: F401
    except ImportError:
        if os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
            raise
        pytest.skip("native extension not built")


def _shard(root: Path, state: dict, *, file_name: str = "weights") -> dict:
    for_chunk = (list(state)[::2], list(state)[1::2])
    owners = {}
    for i, names in enumerate(for_chunk):
        name = f"{file_name}-{i}.safetensors"
        st.save_file({key: state[key] for key in names}, root / name)
        owners.update({key: name for key in names})
    index = {
        "metadata": {"total_size": sum(tensor.nbytes for tensor in state.values())},
        "weight_map": owners,
    }
    _json(root / "model.safetensors.index.json", index)
    return index


def test_fp16_pack_has_sorted_numeric_slots_and_verified_files(tmp_path):
    _require_core()
    snapshot, out = tmp_path / "source", tmp_path / "out"
    tensors = _make_snapshot(snapshot)
    _json(snapshot / "generation_config.json", {"eos_token_id": [5, 6], "do_sample": True})
    manifest_file = pack_qwen2(snapshot, out)
    assert manifest_file == out / "bundle_manifest.json"
    manifest = BundleManifest.from_bytes(manifest_file.read_bytes())
    manifest.verify(out, required_paths=("weights.shield", "arena.json", "native_config.json"))
    graph = json.loads((out / "native_config.json").read_text())
    arena = ArenaManifest.from_bytes((out / "arena.json").read_bytes())
    slots = {name: i for i, name in enumerate(sorted(tensors))}
    assert graph["architecture"] == "shieldtorch-qwen2-causal-v1"
    assert graph["eos_token_id"] == [5, 6]
    assert graph["embedding_slot"] == slots["model.embed_tokens.weight"]
    assert graph["layers"][0]["k_proj"] == {
        "weight_slot": slots["model.layers.0.self_attn.k_proj.weight"],
        "bias_slot": slots["model.layers.0.self_attn.k_proj.bias"],
    }
    assert graph["layers"][0]["o_proj"]["bias_slot"] is None
    assert {tensor.dtype for tensor in arena.tensors} == {"float16"}
    raw = (out / "weights.shield").read_bytes()
    for name, slot in slots.items():
        entry = arena.tensor_entry(slot)
        observed = np.frombuffer(raw, dtype="<f2", count=tensors[name].size, offset=entry.offset)
        np.testing.assert_array_equal(observed, tensors[name].astype(np.float16).reshape(-1))
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        pack_qwen2(snapshot, out)
    assert (out / "weights.shield").read_bytes() == raw


def test_hf_cache_and_shards_with_tied_embeddings(tmp_path):
    _require_core()
    repo = tmp_path / "models--Qwen--fixture"
    snapshot = repo / "snapshots" / ("a" * 40)
    blob_dir = repo / "blobs"
    blob_dir.mkdir(parents=True)
    state = _make_snapshot(
        snapshot,
        config={"tie_word_embeddings": True, "rope_parameters": {"rope_type": "default", "rope_theta": 500_000}},
        weights=False,
    )
    index = _shard(snapshot, state)
    for i, name in enumerate(("config.json", "model.safetensors.index.json", *sorted(set(index["weight_map"].values())))):
        path = snapshot / name
        blob = blob_dir / f"{i:040x}"
        path.rename(blob)
        path.symlink_to(Path("../../blobs") / blob.name)
    out = tmp_path / "out"
    pack_qwen2(snapshot, out, dtype="float32")
    graph = json.loads((out / "native_config.json").read_text())
    arena = ArenaManifest.from_bytes((out / "arena.json").read_bytes())
    assert graph["embedding_slot"] == graph["lm_head_slot"]
    assert graph["rope_theta"] == 500_000
    assert len(arena.tensors) == len(state)
    assert {item.dtype for item in arena.tensors} == {"float32"}


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"model_type": "qwen3"}, "model_type=qwen2"),
        ({"rope_scaling": {"factor": 4.0}}, "RoPE"),
        ({"rope_parameters": {"rope_type": "yarn", "rope_theta": 1e6}}, "RoPE"),
        ({"use_sliding_window": True}, "sliding-window"),
        ({"layer_types": ["sliding_attention"]}, "full-attention"),
        ({"quantization_config": {"method": "test"}}, "quantized"),
        ({"head_dim": 4}, "head_dim"),
        ({"tie_word_embeddings": "yes"}, "booleans"),
        ({"rms_norm_eps": -1e-6}, "rms_norm_eps"),
        ({"eos_token_id": 8}, "eos_token_id"),
    ],
)
def test_incompatible_hf_config_is_refused_before_pack(tmp_path, updates, message):
    snapshot = tmp_path / "snapshot"
    _make_snapshot(snapshot, config=updates, weights=False)
    with pytest.raises(ValueError, match=message):
        pack_qwen2(snapshot, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(("problem", "message"), [
    ("missing", "missing required Qwen2 tensor"),
    ("partial_bias", "missing required Qwen2 tensor"),
    ("shape", "must have shape"),
    ("extra", "unexpected tensor"),
    ("different_tied_head", "tied LM head differs"),
    ("dtype", "not FP16, BF16 or FP32"),
])
def test_tensor_profile_errors_refuse_bundle(tmp_path, problem, message):
    snapshot = tmp_path / "snapshot"
    state = _make_snapshot(snapshot, config={"tie_word_embeddings": problem == "different_tied_head"}, weights=False)
    if problem == "missing":
        del state["model.norm.weight"]
    elif problem == "partial_bias":
        del state["model.layers.0.self_attn.k_proj.bias"]
    elif problem == "shape":
        state["model.norm.weight"] = np.ones(3, dtype=np.float32)
    elif problem == "extra":
        state["unrecognized.weight"] = np.ones(4, dtype=np.float32)
    elif problem == "different_tied_head":
        state["lm_head.weight"] = np.zeros_like(state["model.embed_tokens.weight"])
    else:
        state["model.norm.weight"] = np.ones(4, dtype=np.int32)
    st.save_file(state, snapshot / "model.safetensors")
    with pytest.raises(WeightPackingError, match=message):
        pack_qwen2(snapshot, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(("case", "message"), [
    ("ownership", "tensor ownership"), ("total_size", "metadata.total_size"),
    ("nonlocal", "local .safetensors filenames"),
])
def test_strict_shard_index_checks(tmp_path, case, message):
    snapshot = tmp_path / "snapshot"
    state = _make_snapshot(snapshot, weights=False)
    index = _shard(snapshot, state)
    if case == "ownership":
        index["weight_map"]["model.norm.weight"] = index["weight_map"]["lm_head.weight"]
    elif case == "total_size":
        index["metadata"]["total_size"] += 1
    else:
        index["weight_map"]["model.norm.weight"] = "../weights-0.safetensors"
    _json(snapshot / "model.safetensors.index.json", index)
    with pytest.raises(WeightPackingError, match=message):
        pack_qwen2(snapshot, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_bf16_safetensors_pack_with_numpy_only(tmp_path):
    _require_core()
    bf16 = pytest.importorskip("ml_dtypes")
    snapshot = tmp_path / "snapshot"
    source = _make_snapshot(snapshot, weights=False)
    st.save_file({name: arr.astype(bf16.bfloat16) for name, arr in source.items()}, snapshot / "model.safetensors")
    forbidden_before = {name for name in sys.modules if name.split(".")[0] in {"torch", "transformers"}}
    out = tmp_path / "out"
    pack_qwen2(snapshot, out)
    assert forbidden_before == {name for name in sys.modules if name.split(".")[0] in {"torch", "transformers"}}
    assert (out / "weights.shield").stat().st_size == sum(arr.size * 2 for arr in source.values())


def test_pack_cli_with_framework_imports_blocked(tmp_path):
    _require_core()
    snapshot = tmp_path / "snapshot"
    _make_snapshot(snapshot)
    code = """
import runpy
import sys

class ForbidFrameworks:
    def find_spec(self, name, *_):
        if name.split(".")[0] in {"torch", "transformers"}:
            raise AssertionError(f"offline pack attempted to import {name}")

sys.meta_path.insert(0, ForbidFrameworks())
runpy.run_module("shieldtorch.pack_qwen2", run_name="__main__")
"""
    out = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, "-c", code, str(snapshot), "--output", str(out), "--dtype", "float16"],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert Path(result.stdout.strip()) == out / "bundle_manifest.json"


def test_non_projection_basis_refused_before_writing(tmp_path):
    snapshot = tmp_path / "snapshot"
    _make_snapshot(snapshot)
    out = tmp_path / "out"
    with pytest.raises(WeightPackingError, match="basis conversion is not supported"):
        pack_qwen2(snapshot, out, linear_names=("model.embed_tokens.weight",))
    assert not out.exists()
