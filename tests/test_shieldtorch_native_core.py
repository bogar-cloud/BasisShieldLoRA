"""Functional acceptance for the compiled CPU backend (no protection probing)."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

if os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
    import numpy as np

    from shieldtorch import _core
else:
    _core = pytest.importorskip("shieldtorch._core")
    np = pytest.importorskip("numpy")

from shieldtorch import manifest as manifest_module
from shieldtorch import neurosymbolic
from shieldtorch.bundle import BundleGate, BundleState
from shieldtorch.manifest import BundleEntry, BundleIntegrityError, BundleManifest
from shieldtorch.neurosymbolic import RoleBoundaryError, RoleBoundaryGuard


def test_extension_and_native_math_run_without_importing_torch() -> None:
    program = """
import importlib.machinery
import sys

class ForbidTorch:
    def find_spec(self, name, path=None, target=None):
        if name == 'torch' or name.startswith('torch.'):
            raise AssertionError('native CPU backend imported PyTorch')

sys.meta_path.insert(0, ForbidTorch())
import numpy as np
from shieldtorch import _core

assert _core.__spec__.origin.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES))
x = np.array([[1.0, 2.0]], dtype=np.float32)
w = np.array([[3.0, 4.0]], dtype=np.float32)
np.testing.assert_equal(_core.fused_shield_linear(x, w), [[11.0]])
assert 'torch' not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", program],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_native_bundle_dispatch_checks_exact_size_and_hash_without_python_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    files = {"config.json": '{"model":"учебная"}\r\n'.encode(), "weights/tensor.bin": b"\x00\x01\xff"}
    for name, body in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)

    manifest = BundleManifest.from_root(tmp_path, files)
    assert {
        entry.path: (entry.exact_byte_size, entry.sha256) for entry in manifest.files
    } == {
        name: (len(body), hashlib.sha256(body).hexdigest()) for name, body in files.items()
    }

    def unexpected_python_read(*args: object, **kwargs: object) -> None:
        pytest.fail("the installed native backend did not handle manifest verification")

    monkeypatch.setattr(manifest_module, "_measure", unexpected_python_read)
    manifest.verify(tmp_path, required_paths=files)
    gate: BundleGate[bool] = BundleGate(tmp_path, manifest)
    gate.initialize(lambda bundle: bundle.path("config.json").is_file())
    assert gate.state is BundleState.READY and gate.payload


def test_native_bundle_preserves_missing_and_size_error_types(tmp_path: Path) -> None:
    (tmp_path / "present").write_bytes(b"abc\x00")
    digest = hashlib.sha256(b"abc\x00").hexdigest()
    _core.verify_member(str(tmp_path), "present", 4, digest)

    def never_initialize(bundle: object) -> None:
        pytest.fail("initializer ran before a valid bundle")

    size_gate = BundleGate(
        tmp_path, BundleManifest((BundleEntry("present", 3, digest),))
    )
    with pytest.raises(BundleIntegrityError, match="exact_byte_size"):
        size_gate.initialize(never_initialize)
    assert size_gate.state is BundleState.FAILED

    missing_gate = BundleGate(
        tmp_path, BundleManifest((BundleEntry("absent", 4, digest),))
    )
    with pytest.raises(FileNotFoundError):
        missing_gate.initialize(never_initialize)
    assert missing_gate.state is BundleState.FAILED


def test_native_step_keeps_independent_immutable_counters() -> None:
    from shieldtorch.steps import NativeTokenStepContext

    assert NativeTokenStepContext is _core.TokenStepContext
    start = NativeTokenStepContext(3)
    advanced = start.advance(4)
    assert (start.step, advanced.step, advanced.reset().step) == (3, 7, 0)
    with pytest.raises(OverflowError):
        NativeTokenStepContext(2**64 - 1).advance()


def test_role_guard_dispatches_native_and_preserves_original_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed = []
    assert neurosymbolic._native_role_issue is _core.role_text_issue

    def observe_text(text: str) -> str | None:
        observed.append(text)
        return _core.role_text_issue(text)

    def unexpected_python_validation(*args: object, **kwargs: object) -> None:
        pytest.fail("the installed native backend did not handle role validation")

    monkeypatch.setattr(neurosymbolic, "_native_role_issue", observe_text)
    monkeypatch.setattr(neurosymbolic, "_validate_text_python", unexpected_python_validation)
    system, user = "Answer briefly.", "Короткий ответ?\r\n\tДа. 👩\u200d💻"
    context = RoleBoundaryGuard.validate(system, user)
    assert (context.system_text, context.user_text) == (system, user)
    assert observed == [system, user]
    with pytest.raises(RoleBoundaryError, match="reserved role delimiter"):
        RoleBoundaryGuard.validate(system, "[USER]")


@pytest.mark.parametrize("leading_shape", [(), (2,), (2, 3), (0, 3)])
@pytest.mark.parametrize("with_bias", [True, False])
def test_fused_linear_matches_reference(
    leading_shape: tuple[int, ...], with_bias: bool,
) -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(*leading_shape, 5)).astype("float32")
    weight = rng.normal(size=(4, 5)).astype("float32")
    bias = rng.normal(size=4).astype("float32") if with_bias else None
    expected = x.astype("float64") @ weight.astype("float64").T
    if bias is not None:
        expected += bias
    y = _core.fused_shield_linear(x, weight, bias)
    assert y.dtype == np.dtype("float32")
    assert y.shape == (*leading_shape, 4)
    assert not np.shares_memory(x, y)
    np.testing.assert_allclose(y, expected.astype("float32"), rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(y, _core.fused_shield_linear(x, weight, bias))


@pytest.mark.parametrize("leading_shape", [(), (2, 3), (0, 2)])
def test_fused_rmsnorm_matches_reference(leading_shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(17)
    x = rng.normal(size=(*leading_shape, 5)).astype("float32")
    weight = rng.normal(size=5).astype("float32")
    eps = 2e-5
    x64 = x.astype("float64")
    expected = x64 * weight / np.sqrt(np.mean(x64**2, axis=-1, keepdims=True) + eps)
    y = _core.fused_shield_rmsnorm(x, weight, eps)
    assert y.shape == x.shape
    assert y.dtype == np.dtype("float32")
    assert not np.shares_memory(x, y)
    np.testing.assert_allclose(y, expected.astype("float32"), rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(y, _core.fused_shield_rmsnorm(x, weight, eps))


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("fused_shield_linear", (np.zeros((2, 4), dtype="float32")[:, ::2], np.zeros((1, 2), dtype="float32"))),
        ("fused_shield_linear", (np.zeros((1, 2), dtype="float64"), np.zeros((1, 2), dtype="float32"))),
        ("fused_shield_linear", (np.zeros((1, 2), dtype="float32"), np.zeros((1, 3), dtype="float32"))),
        ("fused_shield_linear", (np.zeros((1, 2), dtype="float32"), np.zeros((1, 2), dtype="float32"), np.zeros(2, dtype="float32"))),
        ("fused_shield_rmsnorm", (np.zeros((1, 2), dtype="float32"), np.zeros(3, dtype="float32"))),
        ("fused_shield_rmsnorm", (np.zeros((1, 2), dtype="float32"), np.zeros(2, dtype="float32"), -1.0)),
    ],
)
def test_fused_ops_reject_ordinary_invalid_tensor_metadata(name: str, args: tuple) -> None:
    with pytest.raises((TypeError, ValueError)):
        getattr(_core, name)(*args)
