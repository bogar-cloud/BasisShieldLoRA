"""Functional checks for explicit native backend selection and FP16 storage."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

if os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
    from shieldtorch import _core
else:
    _core = pytest.importorskip("shieldtorch._core")

from shieldtorch import native_runtime as runtime_module
from shieldtorch.arena import ArenaManifest
from shieldtorch.bundle import BundleGate
from shieldtorch.manifest import BundleManifest
from shieldtorch.native_runtime import NativeRuntime


def _write(root: Path, tensors: list[np.ndarray], **kwargs: object) -> ArenaManifest:
    file = root / "weights.shield"
    entries = _core.write_shield_arena(file, tensors)
    data = file.read_bytes()
    return ArenaManifest.from_native_entries(
        file.name, len(data), hashlib.sha256(data).hexdigest(), entries, **kwargs,
    )


@pytest.fixture
def mixed_arena(tmp_path: Path):
    weight = np.array([[1.25, -2.0, 0.125], [0.5, 1.0, -0.5]], dtype=np.float16)
    bias = np.array([0.75, -1.5], dtype=np.float32)
    norm = np.array([0.5, 1.25, 2.0], dtype=np.float16)
    return _write(tmp_path, [norm, bias, weight]), weight, bias, norm


def test_cpu_widens_fp16_for_native_operators_but_preserves_plain_views(tmp_path: Path, mixed_arena) -> None:
    manifest, weight, bias, norm = mixed_arena
    native = NativeRuntime.from_manifest(tmp_path, manifest)
    assert native.device == "cpu"
    assert native.tensor(2).dtype == np.float16
    assert not native.tensor(2).flags.writeable

    x = np.array([[0.5, 0.75, 1.5], [-1.25, -2.0, 0.125]], dtype=np.float16)
    linear, rms = native.linear(2, 1), native.rmsnorm(0, 1e-5)
    x32 = x.astype(np.float32)
    expected_linear = x32 @ weight.astype(np.float32).T + bias
    expected_rms = x32 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + 1e-5) * norm
    got_linear, got_rms = linear(x), rms(x)
    assert got_linear.dtype == got_rms.dtype == np.float32
    np.testing.assert_array_equal(got_linear, expected_linear)
    np.testing.assert_allclose(got_rms, expected_rms, atol=2e-6)
    np.testing.assert_array_equal(linear(x32), got_linear)
    np.testing.assert_array_equal(rms(x32), got_rms)


def test_cpu_fp16_keyed_round_trip_uses_same_basis(tmp_path: Path) -> None:
    key = bytes(range(32))
    source_digest = hashlib.sha256(b"ordinary fixture inventory").hexdigest()
    before = np.array([[0.25, 1.5, 2.0], [-1.0, 0.125, -0.75]], dtype=np.float32)
    basis = _core.InputBasis(before.shape[-1], key, source_digest, 0)
    mixed = _write(
        tmp_path, [basis.apply(before).astype(np.float16)],
        basis_source_sha256=source_digest, basis_by_slot={0: "cayley-v1"},
    )
    runtime = NativeRuntime.from_manifest(tmp_path, mixed, key=key)
    x = np.array([[1.25, 3.75, -1.0], [1.0, -0.5, -0.25]], dtype=np.float32)
    np.testing.assert_allclose(runtime.linear(0)(x), x @ before.T, rtol=2e-3, atol=2e-3)
    with pytest.raises(ValueError, match="native linear weights"):
        runtime.tensor(0)


@pytest.mark.parametrize("device", ["cuda:", "cuda:-1", "cuda:00", "cuda:2147483648", "mps", "CPU", "cpu:0"])
def test_malformed_device_rejected(tmp_path: Path, mixed_arena, device: str) -> None:
    with pytest.raises(ValueError, match="device must be"):
        NativeRuntime.from_manifest(tmp_path, mixed_arena[0], device=device)


def test_explicit_cuda_unavailable_never_falls_back(tmp_path: Path, mixed_arena, monkeypatch) -> None:
    checks: list[int] = []

    def unavailable(index: int) -> bool:
        checks.append(index)
        return False

    def no_construction(*args: object) -> None:
        pytest.fail("must not construct an operator for an unavailable CUDA device")

    # Test the explicit driver-unavailable branch without needing a CUDA machine.
    fake = SimpleNamespace(CudaLinear=no_construction, CudaRMSNorm=no_construction, cuda_available=unavailable)
    monkeypatch.setattr(runtime_module, "_core", lambda: fake)
    with pytest.raises(RuntimeError, match=r"cuda:7 is unavailable"):
        NativeRuntime.from_manifest(tmp_path, mixed_arena[0], device="cuda:7")
    assert checks == [7]


def test_actual_installed_backend_handles_explicit_cuda_selection(tmp_path: Path, mixed_arena) -> None:
    # This verifies the actual installed backend, not a stand-in.
    manifest, weight, bias, norm = mixed_arena
    if callable(getattr(_core, "CudaLinear", None)):
        if _core.cuda_available(0):
            native = NativeRuntime.from_manifest(tmp_path, manifest, device="cuda")
            assert native.device == "cuda:0"
            x = np.array([[0.5, 0.75, 1.5], [-1.25, -2.0, 0.125]], dtype=np.float32)
            np.testing.assert_allclose(native.linear(2, 1)(x), x @ weight.astype(np.float32).T + bias, atol=2e-6)
            np.testing.assert_allclose(
                native.rmsnorm(0)(x), x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5) * norm,
                atol=2e-6,
            )
            return
        error = r"cuda:0 is unavailable"
    else:
        error = "CUDA backend was not built"
    with pytest.raises(RuntimeError, match=error):
        NativeRuntime.from_manifest(tmp_path, manifest, device="cuda")


def test_cuda_parameter_binding_is_per_operator_and_keeps_storage_dtype(
    tmp_path: Path, mixed_arena, monkeypatch,
) -> None:
    manifest = mixed_arena[0]
    (tmp_path / "arena.json").write_bytes(manifest.to_bytes())
    bundle_manifest = BundleManifest.from_root(tmp_path, ["weights.shield", "arena.json"])
    seen = []

    class CudaLinear:
        def __init__(self, weight, bias, device):
            seen.append(("linear", device, weight.dtype, bias.dtype))

        def __call__(self, x):
            assert x.dtype == np.float32
            seen.append("forward")
            return x

    class CudaRMSNorm:
        def __init__(self, weight, eps, device):
            seen.append(("rmsnorm", device, weight.dtype, eps))

        def __call__(self, x):
            assert x.dtype == np.float32
            seen.append("norm")
            return x

    fake = SimpleNamespace(CudaLinear=CudaLinear, CudaRMSNorm=CudaRMSNorm, cuda_available=lambda device: True)
    monkeypatch.setattr(runtime_module, "_core", lambda: fake)
    gate = BundleGate(tmp_path, bundle_manifest)
    native = gate.initialize(lambda bundle: NativeRuntime.from_bundle(bundle, "arena.json", device="cuda:2"))
    assert gate.ready
    assert native.device == "cuda:2"
    linear, rms = native.linear(2, 1), native.rmsnorm(0, 1e-4)
    x = np.ones((1, 3), dtype=np.float16)
    linear(x)
    linear(x)
    rms(x)
    assert seen == [
        ("linear", 2, np.dtype("float16"), np.dtype("float32")),
        ("rmsnorm", 2, np.dtype("float16"), 1e-4),
        "forward", "forward", "norm",
    ]
