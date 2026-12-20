"""Normal numerical validity of the native linear change of coordinates."""

from __future__ import annotations

import hashlib
import os

import pytest

if os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
    import numpy as np

    from shieldtorch import _core
else:
    _core = pytest.importorskip("shieldtorch._core")
    np = pytest.importorskip("numpy")


_KEY = bytes(range(32))  # Public, deterministic test fixture.
_SOURCE_DIGEST = hashlib.sha256(b"example prepack source manifest").hexdigest()
_SLOT = 7


@pytest.mark.parametrize("leading_shape", [(), (2,), (2, 3)])
@pytest.mark.parametrize("width", [1, 4, 5, 16])
def test_paired_basis_preserves_normal_linear_result(
    leading_shape: tuple[int, ...], width: int,
) -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(*leading_shape, width)).astype(np.float32)
    weights = rng.normal(size=(6, width)).astype(np.float32)
    bias = rng.normal(size=6).astype(np.float32)
    basis = _core.InputBasis(width, _KEY, _SOURCE_DIGEST, _SLOT)
    transformed_x = basis.apply(x)
    transformed_weights = _core.apply_input_basis(weights, _KEY, _SOURCE_DIGEST, _SLOT)

    assert basis.width == width
    expected = x.astype(np.float64) @ weights.astype(np.float64).T
    expected += bias
    actual = _core.fused_shield_linear(transformed_x, transformed_weights, bias)
    np.testing.assert_allclose(actual, expected.astype(np.float32), rtol=2e-6, atol=2e-6)

    np.testing.assert_array_equal(transformed_weights, basis.apply(weights))
    np.testing.assert_array_equal(transformed_x, basis.apply(x))
    np.testing.assert_array_equal(
        transformed_x, _core.apply_input_basis(x, _KEY, _SOURCE_DIGEST, _SLOT)
    )
    assert not np.shares_memory(x, transformed_x)
    assert transformed_x.flags.c_contiguous
    assert transformed_x.dtype == np.dtype(np.float32)
    assert transformed_x.shape == x.shape


def test_basis_preserves_row_inner_products() -> None:
    width = 11
    coordinates = _core.InputBasis(width, _KEY, _SOURCE_DIGEST, _SLOT)
    rows = np.random.default_rng(13).normal(size=(5, width)).astype(np.float32)
    mapped = coordinates.apply(rows)
    expected = rows.astype(np.float64) @ rows.astype(np.float64).T
    actual = mapped.astype(np.float64) @ mapped.astype(np.float64).T
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_readonly_empty_array_preserves_shape_and_dtype() -> None:
    x = np.empty((0, 3, 5), dtype=np.float32)
    x.flags.writeable = False
    y = _core.apply_input_basis(x, _KEY, _SOURCE_DIGEST, _SLOT)
    assert y.shape == x.shape
    assert y.dtype == x.dtype
    assert y.flags.owndata


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_basis_rejects_nonfinite_input(value: float) -> None:
    x = np.array([1.0, value, 0.0], dtype=np.float32)
    with pytest.raises(ValueError, match="finite"):
        _core.apply_input_basis(x, _KEY, _SOURCE_DIGEST, _SLOT)


def test_array_contract_is_explicit() -> None:
    basis = _core.InputBasis(4, _KEY, _SOURCE_DIGEST, _SLOT)
    with pytest.raises(AttributeError):
        basis.width = 3
    with pytest.raises(TypeError, match="float32"):
        basis.apply(np.ones(4, dtype=np.float64))
    with pytest.raises(ValueError, match="C-contiguous"):
        basis.apply(np.ones(8, dtype=np.float32)[::2])
    with pytest.raises(ValueError, match="width"):
        basis.apply(np.ones(3, dtype=np.float32))
    with pytest.raises(ValueError, match="positive final axis"):
        _core.apply_input_basis(np.ones((2, 0), dtype=np.float32), _KEY, _SOURCE_DIGEST, _SLOT)


def test_parameter_contract_is_explicit() -> None:
    with pytest.raises(TypeError, match="width.*int"):
        _core.InputBasis(True, _KEY, _SOURCE_DIGEST, _SLOT)
    with pytest.raises(ValueError, match="basis width"):
        _core.InputBasis(0, _KEY, _SOURCE_DIGEST, _SLOT)
    with pytest.raises(TypeError, match="raw bytes"):
        _core.InputBasis(3, bytearray(_KEY), _SOURCE_DIGEST, _SLOT)
    with pytest.raises(ValueError, match="32 and 4096"):
        _core.InputBasis(3, b"short", _SOURCE_DIGEST, _SLOT)
    with pytest.raises(TypeError, match="source_digest_hex.*str"):
        _core.InputBasis(3, _KEY, _SOURCE_DIGEST.encode(), _SLOT)
    with pytest.raises(ValueError, match="SHA-256"):
        _core.InputBasis(3, _KEY, "not-a-digest", _SLOT)
    with pytest.raises(TypeError, match="slot.*int"):
        _core.InputBasis(3, _KEY, _SOURCE_DIGEST, True)
    with pytest.raises(ValueError, match="slot.*uint64"):
        _core.InputBasis(3, _KEY, _SOURCE_DIGEST, -1)
    with pytest.raises(ValueError, match="slot.*uint64"):
        _core.InputBasis(3, _KEY, _SOURCE_DIGEST, 2**64)
