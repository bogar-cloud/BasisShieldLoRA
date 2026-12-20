"""CPU correctness tests for the Torch-independent Qwen2 SwiGLU operator."""

from __future__ import annotations

import os

import pytest

if os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
    import numpy as np

    from shieldtorch import _core
else:
    _core = pytest.importorskip("shieldtorch._core")
    np = pytest.importorskip("numpy")
    if not hasattr(_core, "qwen2_swiglu"):
        pytest.skip("native module does not include Qwen2 SwiGLU", allow_module_level=True)


def _reference(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    g = gate.astype(np.float64)
    return (g * np.exp(-np.logaddexp(0.0, -g)) * up).astype(np.float32)


@pytest.mark.parametrize("shape", [(9,), (4, 17), (2, 3, 5)])
def test_swiglu_matches_numpy_reference(shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(42)
    gate = rng.normal(0.0, 3.0, size=shape).astype(np.float32)
    up = rng.normal(size=shape).astype(np.float32)
    before_gate, before_up = gate.copy(), up.copy()
    actual = _core.qwen2_swiglu(gate, up)
    assert actual.shape == shape and actual.dtype == np.dtype(np.float32)
    assert actual.flags.owndata and actual.flags.c_contiguous
    assert not np.shares_memory(actual, gate) and not np.shares_memory(actual, up)
    np.testing.assert_array_equal(gate, before_gate)
    np.testing.assert_array_equal(up, before_up)
    np.testing.assert_allclose(actual, _reference(gate, up), atol=1e-7, rtol=2e-6)
    np.testing.assert_array_equal(actual, _core.qwen2_swiglu(gate, up))


def test_swiglu_is_stable_for_finite_extremes() -> None:
    gate = np.array([-1000.0, -100.0, -90.0, -0.0, 0.0, 90.0, 1000.0], dtype=np.float32)
    up = np.array([3.0, 1e30, -1e20, 1.0, -1.0, -2.0, 3.0], dtype=np.float32)
    actual = _core.qwen2_swiglu(gate, up)
    np.testing.assert_allclose(actual, _reference(gate, up), atol=0.0, rtol=2e-6)
    assert bool(np.isfinite(actual).all())
    assert actual[1] < 0 and actual[2] > 0  # neither is spuriously rounded to zero


def test_swiglu_wide_output_range_returns_signed_infinity() -> None:
    gate = np.array([100.0, 100.0], dtype=np.float32)
    largest = np.finfo(np.float32).max
    up = np.array([largest, -largest], dtype=np.float32)
    out = _core.qwen2_swiglu(gate, up)
    assert np.isposinf(out[0]) and np.isneginf(out[1])


def test_accepts_readonly_inputs() -> None:
    gate = np.array([[0.5, 1.0, -2.0]], dtype=np.float32)
    up = np.ones_like(gate)
    gate.flags.writeable = False
    up.flags.writeable = False
    actual = _core.qwen2_swiglu(gate, up)
    assert actual.flags.writeable
    np.testing.assert_allclose(actual, _reference(gate, up), atol=1e-7, rtol=2e-6)


@pytest.mark.parametrize("shape_g,shape_u", [((), ()), ((2, 0), (2, 0)), ((2, 3), (3, 2)), ((3,), (1, 3))])
def test_validation_requires_matching_nonempty_shape(
    shape_g: tuple[int, ...], shape_u: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match="same nonempty shape"):
        _core.qwen2_swiglu(np.zeros(shape_g, dtype=np.float32), np.zeros(shape_u, dtype=np.float32))


def test_validation_requires_native_contiguous_aligned_float32() -> None:
    native = np.zeros((2, 3), dtype=np.float32)
    with pytest.raises(TypeError, match="float32"):
        _core.qwen2_swiglu(native.astype(np.float16), native)
    other_endian = native.astype(np.dtype(np.float32).newbyteorder("S"))
    with pytest.raises(TypeError, match="float32"):
        _core.qwen2_swiglu(native, other_endian)
    noncontiguous = np.zeros((2, 6), dtype=np.float32)[:, ::2]
    with pytest.raises(ValueError, match="C-contiguous"):
        _core.qwen2_swiglu(native, noncontiguous)
    misaligned = np.ndarray((2, 3), dtype=np.float32, buffer=bytearray(25), offset=1)
    with pytest.raises(ValueError, match="aligned"):
        _core.qwen2_swiglu(misaligned, native)
    with pytest.raises(TypeError):
        _core.qwen2_swiglu(native.tolist(), native)
