"""Functional tests for the Torch-independent Qwen2 rotary operator."""

from __future__ import annotations

import os

import pytest

if os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
    import numpy as np

    from shieldtorch import _core
else:
    _core = pytest.importorskip("shieldtorch._core")
    np = pytest.importorskip("numpy")
    if not hasattr(_core, "qwen2_rope"):
        pytest.skip("native module does not include Qwen2 RoPE", allow_module_level=True)


def _reference(x: np.ndarray, start: int, theta: float) -> np.ndarray:
    width = x.shape[-1]
    exponents = np.arange(0, width, 2, dtype=np.float32) / np.float32(width)
    inverse_frequency = np.float32(1) / np.power(np.float32(theta), exponents)
    positions = np.arange(start, start + x.shape[0], dtype=np.float32)
    angle = positions[:, None] * inverse_frequency[None, :]
    phase = np.concatenate((angle, angle), axis=-1)[:, None, :]
    first, second = np.split(x, 2, axis=-1)
    rotated = np.concatenate((-second, first), axis=-1)
    return x * np.cos(phase) + rotated * np.sin(phase)


@pytest.mark.parametrize(
    "shape,start,theta",
    [((4, 3, 8), 0, 10000.0), ((5, 2, 6), 19, 1000000.0), ((2, 4, 2), 7, 10000.0)],
)
def test_qwen2_rope_matches_numpy(
    shape: tuple[int, int, int], start: int, theta: float,
) -> None:
    x = np.random.default_rng(42).standard_normal(shape).astype(np.float32)
    original = x.copy()
    actual = _core.qwen2_rope(x, start, theta)
    assert actual.shape == shape and actual.dtype == np.dtype(np.float32)
    assert actual.flags.c_contiguous and actual.flags.owndata
    assert not np.shares_memory(x, actual)
    np.testing.assert_array_equal(x, original)
    np.testing.assert_allclose(actual, _reference(x, start, theta), rtol=2e-6, atol=2e-6)


def test_prefill_and_split_decode_use_same_absolute_positions() -> None:
    x = np.random.default_rng(17).normal(size=(6, 3, 16)).astype(np.float32)
    start = 1021
    whole = _core.qwen2_rope(x, start, 1000000.0)
    chunks = [_core.qwen2_rope(x[:2], start, 1000000.0)]
    chunks.extend(_core.qwen2_rope(x[i:i + 1], start + i, 1000000.0) for i in range(2, 6))
    np.testing.assert_array_equal(whole, np.concatenate(chunks))
    np.testing.assert_array_equal(whole, _core.qwen2_rope(x, start, 1000000.0))


def test_zero_position_identity_and_empty_token_axis() -> None:
    x = np.arange(12, dtype=np.float32).reshape(1, 2, 6)
    np.testing.assert_array_equal(_core.qwen2_rope(x, 0, 10000.0), x)
    empty = _core.qwen2_rope(np.empty((0, 2, 6), dtype=np.float32), 0, 10000.0)
    assert empty.dtype == np.dtype(np.float32) and empty.shape == (0, 2, 6)


@pytest.mark.parametrize("shape", [(3, 4), (1, 2, 3), (2, 0, 4), (1, 2, 0)])
def test_rejects_bad_shapes(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="even head_dim"):
        _core.qwen2_rope(np.zeros(shape, dtype=np.float32), 0, 10000.0)


def test_requires_exact_dtype_contiguity_and_alignment() -> None:
    with pytest.raises(TypeError, match="float32"):
        _core.qwen2_rope(np.zeros((1, 2, 4), dtype=np.float64), 0, 10000.0)
    with pytest.raises(ValueError, match="C-contiguous"):
        _core.qwen2_rope(np.zeros((1, 2, 8), dtype=np.float32)[..., ::2], 0, 10000.0)
    raw = bytearray(1 + 8 * np.dtype(np.float32).itemsize)
    misaligned = np.ndarray((1, 2, 4), dtype=np.float32, buffer=raw, offset=1)
    with pytest.raises(ValueError, match="aligned"):
        _core.qwen2_rope(misaligned, 0, 10000.0)


@pytest.mark.parametrize("position", [-1, 2**31 - 1, 2**31, 2**80])
def test_rejects_out_of_range_positions(position: int) -> None:
    with pytest.raises(ValueError, match="position"):
        _core.qwen2_rope(np.ones((2, 1, 4), dtype=np.float32), position, 10000.0)


def test_boolean_is_not_a_position_and_upper_endpoint_is_valid() -> None:
    x = np.ones((1, 1, 4), dtype=np.float32)
    with pytest.raises(TypeError, match="position_start"):
        _core.qwen2_rope(x, True, 10000.0)
    y = _core.qwen2_rope(x, 2**31 - 1, 10000.0)
    assert bool(np.isfinite(y).all())


@pytest.mark.parametrize("theta", [0.0, -0.5, float("nan"), float("inf"), 1e100, 1e-100])
def test_invalid_theta_rejected(theta: float) -> None:
    with pytest.raises(ValueError, match="theta"):
        _core.qwen2_rope(np.ones((1, 1, 4), dtype=np.float32), 0, theta)
