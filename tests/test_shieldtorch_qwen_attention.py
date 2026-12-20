"""Functional tests for the Torch-independent Qwen2 GQA operator."""

from __future__ import annotations

import os

import pytest

if os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
    import numpy as np

    from shieldtorch import _core
else:
    _core = pytest.importorskip("shieldtorch._core")
    np = pytest.importorskip("numpy")
    if not hasattr(_core, "qwen2_gqa"):
        pytest.skip("native module does not include Qwen2 GQA", allow_module_level=True)


def _reference(q: np.ndarray, k: np.ndarray, v: np.ndarray, start: int) -> np.ndarray:
    # Independent dense reference, repeating K/V exactly as the conventional
    # grouped-query definition. Only the tiny test fixtures use this layout.
    groups = q.shape[1] // k.shape[1]
    query = q.astype(np.float64).transpose(1, 0, 2)
    key = np.repeat(k, groups, axis=1).astype(np.float64).transpose(1, 0, 2)
    value = np.repeat(v, groups, axis=1).astype(np.float64).transpose(1, 0, 2)
    logits = (query @ key.transpose(0, 2, 1)) / np.sqrt(q.shape[2])
    visible = np.arange(k.shape[0])[None, :] <= (start + np.arange(q.shape[0]))[:, None]
    logits = np.where(visible[None], logits, -np.inf)
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    return (weights @ value).transpose(1, 0, 2).astype(np.float32)


@pytest.mark.parametrize(
    "tq,tk,hq,hk,d,start",
    [(4, 4, 4, 2, 8, 0), (3, 10, 6, 2, 7, 4), (5, 5, 1, 1, 3, 0), (1, 12, 8, 1, 16, 11)],
)
def test_qwen2_gqa_matches_dense_numpy(tq, tk, hq, hk, d, start) -> None:
    rng = np.random.default_rng(42)
    q = rng.normal(size=(tq, hq, d)).astype(np.float32)
    k = rng.normal(size=(tk, hk, d)).astype(np.float32)
    v = rng.normal(size=(tk, hk, d)).astype(np.float32)
    originals = tuple(x.copy() for x in (q, k, v))
    actual = _core.qwen2_gqa(q, k, v, start)
    assert actual.shape == q.shape and actual.dtype == np.dtype(np.float32)
    assert actual.flags.owndata and actual.flags.c_contiguous
    for array, before in zip((q, k, v), originals, strict=True):
        assert not np.shares_memory(actual, array)
        np.testing.assert_array_equal(array, before)
    np.testing.assert_allclose(actual, _reference(q, k, v, start), rtol=2e-6, atol=2e-6)


def test_cached_chunks_equal_prefill_and_cache_views_do_not_need_a_copy() -> None:
    rng = np.random.default_rng(87)
    q = rng.normal(size=(8, 6, 4)).astype(np.float32)
    k = rng.normal(size=(8, 2, 4)).astype(np.float32)
    v = rng.normal(size=(8, 2, 4)).astype(np.float32)
    k.setflags(write=False)
    v.setflags(write=False)
    whole = _core.qwen2_gqa(q, k, v, 0)
    chunks = [(_core.qwen2_gqa(q[a:b], k[:b], v[:b], a)) for a, b in ((0, 3), (3, 5), (5, 6), (6, 8))]
    np.testing.assert_array_equal(whole, np.concatenate(chunks))
    np.testing.assert_array_equal(whole, _core.qwen2_gqa(q, k, v, 0))


def test_softmax_stays_finite_and_group_mapping_respects_causality() -> None:
    q = np.full((2, 4, 3), 1e30, dtype=np.float32)
    k = np.full((3, 2, 3), 1e30, dtype=np.float32)
    # Each group's second token is the unique winner once it becomes visible.
    # The third K/V row is newer than all queries and must not affect output.
    k[1] *= 2
    k[2] *= 3
    v = np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]],
                  [[99, 99, 99], [99, 99, 99]]], dtype=np.float32)
    got = _core.qwen2_gqa(q, k, v, 0)
    assert np.isfinite(got).all()
    np.testing.assert_array_equal(got, np.repeat(v[:2], 2, axis=1))


def test_empty_query_is_an_owned_empty_float32_array() -> None:
    q = np.empty((0, 4, 8), dtype=np.float32)
    k = np.empty((0, 2, 8), dtype=np.float32)
    actual = _core.qwen2_gqa(q, k, k, 0)
    assert actual.shape == q.shape and actual.dtype == q.dtype
    assert actual.flags.owndata


@pytest.mark.parametrize(
    "q_shape,k_shape,v_shape,error",
    [
        ((2, 4), (2, 2, 4), (2, 2, 4), "expected q"),
        ((2, 4, 4), (2, 2, 4), (3, 2, 4), "k/v shapes"),
        ((2, 4, 3), (2, 2, 4), (2, 2, 4), "head_dim"),
        ((2, 3, 4), (2, 2, 4), (2, 2, 4), "divisible"),
        ((2, 4, 0), (2, 2, 0), (2, 2, 0), "geometry"),
        ((2, 4, 4), (2, 0, 4), (2, 0, 4), "geometry"),
    ],
)
def test_rejects_bad_geometry(q_shape, k_shape, v_shape, error) -> None:
    q, k, v = (np.zeros(shape, dtype=np.float32) for shape in (q_shape, k_shape, v_shape))
    with pytest.raises(ValueError, match=error):
        _core.qwen2_gqa(q, k, v, 0)


@pytest.mark.parametrize("start", [-1, 1, 2, 2**80])
def test_rejects_positions_without_corresponding_cache_prefix(start: int) -> None:
    q = np.ones((2, 2, 2), dtype=np.float32)
    k = np.ones((2, 1, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="position"):
        _core.qwen2_gqa(q, k, k, start)


def test_requires_exact_dtype_contiguity_alignment_and_integer_position() -> None:
    q = np.ones((2, 4, 4), dtype=np.float32)
    k = np.ones((2, 2, 4), dtype=np.float32)
    with pytest.raises(TypeError, match="q must have native-endian float32"):
        _core.qwen2_gqa(q.astype(np.float64), k, k, 0)
    with pytest.raises(TypeError, match="k must have native-endian float32"):
        _core.qwen2_gqa(q, k.astype(k.dtype.newbyteorder("S")), k, 0)
    with pytest.raises(ValueError, match="v must be C-contiguous"):
        _core.qwen2_gqa(q, k, np.zeros((2, 2, 8), dtype=np.float32)[..., ::2], 0)
    unaligned = np.ndarray(k.shape, dtype=np.float32, buffer=bytearray(k.nbytes + 1), offset=1)
    with pytest.raises(ValueError, match="k must be aligned"):
        _core.qwen2_gqa(q, unaligned, k, 0)
    with pytest.raises(TypeError, match="position_start"):
        _core.qwen2_gqa(q, k, k, True)


def test_nonfinite_scores_and_values_have_explicit_errors() -> None:
    q = np.ones((1, 2, 2), dtype=np.float32)
    k = np.ones((1, 1, 2), dtype=np.float32)
    inf = np.full_like(k, np.inf)
    with pytest.raises(ValueError, match="scores must be finite"):
        _core.qwen2_gqa(q, inf, k, 0)
    with pytest.raises(ValueError, match="values must be finite"):
        _core.qwen2_gqa(q, k, inf, 0)
