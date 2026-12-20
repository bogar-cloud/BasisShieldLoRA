"""Functional tests for explicit FP16 weight storage and ordinary basis parity."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys

import pytest

if os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
    import numpy as np
    from safetensors import numpy as st_np
    from shieldtorch import _core
else:
    np = pytest.importorskip("numpy")
    st_np = pytest.importorskip("safetensors.numpy")
    _core = pytest.importorskip("shieldtorch._core")

from shieldtorch.arena import ArenaManifest
from shieldtorch.pack_weights import WeightPackingError, pack_tensor_state, pack_weights


@pytest.mark.parametrize("dtype,item_size", [("float32", 4), ("float16", 2)])
def test_packer_cli_storage_dtype_and_default(
    tmp_path: Path, dtype: str, item_size: int,
) -> None:
    source = tmp_path / "weights.safetensors"
    tensor = np.array([[1.0003, -0.5], [2.002, 0.125]], dtype=np.float32)
    bias = np.array([3.001, -0.25], dtype=np.float32)
    st_np.save_file({"z_weight": tensor, "a_bias": bias}, source)
    arena = tmp_path / "output.shield"
    index = tmp_path / "arena.json"
    flags = [] if dtype == "float32" else ["--dtype", dtype]
    packed = subprocess.run(
        [
            sys.executable, "-B", "-m", "shieldtorch.pack_weights", str(source),
            "--output", str(arena), "--manifest", str(index), *flags,
        ],
        capture_output=True, text=True, timeout=60,
    )
    assert packed.returncode == 0, packed.stdout + packed.stderr
    manifest = ArenaManifest.from_bytes(index.read_bytes())
    raw = bias.astype(f"<f{item_size}").tobytes() + tensor.astype(f"<f{item_size}").tobytes()
    assert arena.read_bytes() == raw
    assert manifest.exact_byte_size == len(raw)
    assert manifest.sha256 == hashlib.sha256(raw).hexdigest()
    assert [entry.dtype for entry in manifest.tensors] == [dtype, dtype]
    assert [entry.offset for entry in manifest.tensors] == [0, bias.size * item_size]
    assert all(name not in index.read_text() for name in ("z_weight", "a_bias"))
    loaded = manifest.load(tmp_path)
    np.testing.assert_array_equal(loaded.tensor(0), bias.astype(dtype))
    np.testing.assert_array_equal(loaded.tensor(1), tensor.astype(dtype))


def test_fp16_basis_is_applied_in_float32_before_packing(tmp_path: Path) -> None:
    key = bytes(range(32))
    key_file = tmp_path / "operator.key"
    key_file.write_bytes(key)
    key_file.chmod(0o600)
    digest = hashlib.sha256(b"trusted synthetic input manifest").hexdigest()
    original = np.array([[0.805, -0.52, 0.31], [-0.67, 1.25, 0.825]], dtype=np.float32)
    arena = tmp_path / "weights.shield"
    index = tmp_path / "arena.json"
    manifest = pack_tensor_state(
        {"linear.weight": original}, arena, index, dtype="float16",
        linear_names=("linear.weight",), basis_key_file=key_file, source_digest_hex=digest,
    )
    expected_storage = _core.apply_input_basis(original, key, digest, 0).astype(np.float16)
    assert manifest.tensors[0].basis == "cayley-v1"
    assert manifest.basis_source_sha256 == digest
    assert arena.read_bytes() == expected_storage.astype("<f2", copy=False).tobytes()
    features = np.array([[0.75, -1.25, 2.0]], dtype=np.float32)
    changed_features = _core.apply_input_basis(features, key, digest, 0)
    roundtrip = _core.fused_shield_linear(
        changed_features, manifest.load(tmp_path).tensor(0).astype(np.float32)
    )
    np.testing.assert_allclose(roundtrip, features @ original.T, rtol=2e-3, atol=2e-3)


def test_explicit_fp16_overflow_never_publishes_files(tmp_path: Path) -> None:
    source = tmp_path / "finite-f32.safetensors"
    st_np.save_file({"weight": np.array([7.0e4], dtype=np.float32)}, source)
    arena = tmp_path / "missing.shield"
    index = tmp_path / "missing.json"
    with pytest.raises(WeightPackingError, match="float16 overflow"):
        pack_weights(source, arena, index, dtype="float16")
    assert not arena.exists() and not index.exists()
    # The unrequested (default) profile still preserves the FP32 value.
    manifest = pack_weights(source, arena, index)
    np.testing.assert_array_equal(
        manifest.load(tmp_path).tensor(0), np.array([7.0e4], dtype=np.float32),
    )


def test_bf16_safetensors_pack_to_fp16_without_loading_torch(tmp_path: Path) -> None:
    if os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
        import ml_dtypes  # noqa: F401
    else:
        pytest.importorskip("ml_dtypes")
    import torch  # Test fixture creation only; the packer subprocess forbids it.
    from safetensors.torch import save_file

    source = tmp_path / "weights.safetensors"
    values = torch.tensor([[1.125, -0.75], [0.0625, 1.375]], dtype=torch.bfloat16)
    save_file({"weight": values}, source)
    arena = tmp_path / "blocked.shield"
    index = tmp_path / "blocked.json"
    runner = """
import sys
from importlib.abc import MetaPathFinder
class NoTorch(MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise AssertionError("offline Safetensors packer imported Torch")
sys.meta_path.insert(0, NoTorch())
from shieldtorch.pack_weights import pack_weights
pack_weights(*sys.argv[1:], dtype="float16")
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", runner, str(source), str(arena), str(index)],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    manifest = ArenaManifest.from_bytes(index.read_bytes())
    assert manifest.tensors[0].dtype == "float16"
    np.testing.assert_array_equal(
        manifest.load(tmp_path).tensor(0), values.float().numpy().astype(np.float16),
    )


def test_trusted_bf16_bin_pack_to_fp16(tmp_path: Path) -> None:
    import torch

    source = tmp_path / "fixture.bin"
    values = torch.tensor([[1.125, -0.75], [0.0625, 1.375]], dtype=torch.bfloat16)
    torch.save({"weight": values}, source)
    arena = tmp_path / "packed.shield"
    index = tmp_path / "packed.json"
    with pytest.raises(WeightPackingError, match="trusted-bin"):
        pack_weights(source, arena, index, dtype="float16")
    assert not arena.exists() and not index.exists()
    manifest = pack_weights(source, arena, index, dtype="float16", trusted_bin=True)
    assert manifest.exact_byte_size == 8
    np.testing.assert_array_equal(
        manifest.load(tmp_path).tensor(0), values.float().numpy().astype(np.float16),
    )
