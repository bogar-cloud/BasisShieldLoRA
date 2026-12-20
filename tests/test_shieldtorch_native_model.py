"""Functional tests for the explicit Torch-free CPU causal profile."""

import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from shieldtorch.arena import ArenaManifest
from shieldtorch.bundle import BundleGate
from shieldtorch.manifest import BundleManifest
from shieldtorch.native_model import NativeCausalLM, NativeCausalLMOutput, NativeModelConfigError


try:
    core = importlib.import_module("shieldtorch._core")
except ModuleNotFoundError as err:
    if err.name != "shieldtorch._core" or os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
        raise
    pytest.skip("native extension is not built", allow_module_level=True)


def _fixture(root: Path, *, config_patch=None, config_bytes=None):
    embedding = np.array([[1, 0], [0, 2], [1, 1]], dtype=np.float32)
    hidden = np.array([[2, 0], [0, 0.5]], dtype=np.float32)
    bias = np.array([0.25, -0.25], dtype=np.float32)
    scale = np.array([1.25, 0.75], dtype=np.float32)
    head = np.array([[0, -1], [1, 0], [-1, 1]], dtype=np.float32)
    arrays = [embedding, hidden, bias, scale, head]
    arena = root / "weights.shield"
    records = core.write_shield_arena(arena, arrays)
    payload = arena.read_bytes()
    arena_index = ArenaManifest.from_native_entries(
        arena.name, len(payload), hashlib.sha256(payload).hexdigest(), records
    )
    (root / "arena.json").write_bytes(arena_index.to_bytes())
    config = {
        "schema_version": 1,
        "architecture": "shieldtorch-linear-causal-v1",
        "arena_manifest": "arena.json",
        "embedding_slot": 0,
        "layers": [
            {"op": "linear", "weight_slot": 1, "bias_slot": 2},
            {"op": "rmsnorm", "weight_slot": 3, "eps": 1e-5},
            {"op": "linear", "weight_slot": 4, "bias_slot": None},
        ],
    }
    if config_patch:
        config.update(config_patch)
    (root / "native_config.json").write_bytes(
        json.dumps(config).encode("utf-8") if config_bytes is None else config_bytes
    )
    manifest = BundleManifest.from_root(root, ["native_config.json", "arena.json", "weights.shield"])
    return manifest, arrays


def _reference(arrays, ids):
    embedding, hidden, bias, scale, head = [x.astype(np.float64) for x in arrays]
    mid = embedding[ids] @ hidden.T + bias
    norm = mid / np.sqrt(np.mean(mid**2, axis=-1, keepdims=True) + 1e-5)
    return (norm * scale) @ head.T


def test_native_profile_from_bundle_forward_and_greedy(tmp_path):
    manifest, arrays = _fixture(tmp_path)
    gate = BundleGate(tmp_path, manifest)
    model = gate.initialize(NativeCausalLM.from_pretrained)
    assert gate.ready and gate.payload is model
    assert model.vocab_size == 3
    ids = np.array([[0, 1], [2, 0]], dtype=np.int64)
    output = model(ids)
    assert isinstance(output, NativeCausalLMOutput)
    assert output.logits.shape == (2, 2, 3) and output.logits.dtype == np.float32
    np.testing.assert_allclose(output.logits, _reference(arrays, ids), atol=1e-6, rtol=1e-6)
    expected = ids.copy()
    for _ in range(5):
        next_ids = np.argmax(_reference(arrays, expected[:, -1:]), axis=-1)
        expected = np.concatenate((expected, next_ids), axis=-1)
    np.testing.assert_array_equal(model.generate(ids, max_new_tokens=5), expected)
    np.testing.assert_array_equal(model.generate(ids, max_new_tokens=5), expected)
    result = model.generate(ids, max_new_tokens=0)
    assert result is not ids
    np.testing.assert_array_equal(result, ids)


@pytest.mark.parametrize(
    ("config_patch", "message"),
    [
        ({"architecture": "Qwen2ForCausalLM"}, "unsupported architecture"),
        ({"schema_version": True}, "schema_version"),
        ({"unexpected": True}, "fields"),
        ({"layers": [{"op": "attention", "weight_slot": 1}]}, "unsupported native layer"),
        ({"layers": [{"op": "linear", "weight_slot": 1, "bias_slot": None}]}, "vocabulary"),
        ({"layers": [{"op": "rmsnorm", "weight_slot": 3, "eps": 1e-5}]}, "must end"),
        (
            {"layers": [{"op": "rmsnorm", "weight_slot": 3, "eps": False},
                        {"op": "linear", "weight_slot": 4, "bias_slot": None}]},
            "eps",
        ),
        (
            {"layers": [{"op": "rmsnorm", "weight_slot": 4, "eps": 1e-5},
                        {"op": "linear", "weight_slot": 4, "bias_slot": None}]},
            "scale does not match",
        ),
    ],
)
def test_invalid_profile_stays_not_ready(tmp_path, config_patch, message):
    manifest, _ = _fixture(tmp_path, config_patch=config_patch)
    gate = BundleGate(tmp_path, manifest)
    with pytest.raises(NativeModelConfigError, match=message):
        gate.initialize(NativeCausalLM.from_pretrained)
    assert not gate.ready


def test_reject_duplicate_config_field(tmp_path):
    manifest, _ = _fixture(tmp_path, config_bytes=b'{"schema_version":1,"schema_version":1}')
    gate = BundleGate(tmp_path, manifest)
    with pytest.raises(NativeModelConfigError, match="duplicate"):
        gate.initialize(NativeCausalLM.from_pretrained)
    assert not gate.ready


def test_explicit_cpu_and_greedy_contract(tmp_path):
    manifest, _ = _fixture(tmp_path)
    model = BundleGate(tmp_path, manifest).initialize(NativeCausalLM.from_pretrained)
    with pytest.raises(TypeError, match="VerifiedBundle"):
        NativeCausalLM.from_pretrained("Qwen/example")
    for value in (np.array([[2]], dtype=np.int32), [0], np.array([[True]])):
        with pytest.raises(TypeError, match="int64 NumPy"):
            model(value)
    for value in (np.array([2], dtype=np.int64), np.empty((1, 0), dtype=np.int64)):
        with pytest.raises(ValueError, match="shape"):
            model(value)
    with pytest.raises(ValueError, match="vocabulary"):
        model(np.array([[3]], dtype=np.int64))
    with pytest.raises(ValueError, match="do_sample=False"):
        model.generate(np.array([[0]], dtype=np.int64), do_sample=True)
    with pytest.raises(ValueError, match="max_new_tokens"):
        model.generate(np.array([[0]], dtype=np.int64), max_new_tokens=False)


def test_native_execution_does_not_import_torch_or_transformers(tmp_path):
    manifest, _ = _fixture(tmp_path)
    manifest_path = tmp_path / "bundle.json"
    manifest_path.write_bytes(manifest.to_bytes())
    code = """
import sys
from pathlib import Path
import numpy as np
from shieldtorch.bundle import BundleGate
from shieldtorch.manifest import BundleManifest
from shieldtorch.native_model import NativeCausalLM

root = Path(sys.argv[1])
manifest = BundleManifest.from_bytes((root / "bundle.json").read_bytes())
model = BundleGate(root, manifest).initialize(NativeCausalLM.from_pretrained)
assert model.generate(np.array([[0]], dtype=np.int64), max_new_tokens=2).shape == (1, 3)
assert "torch" not in sys.modules and "transformers" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True)
