"""CPU primitive parity for true positions stored in a different row order."""

import os

import pytest

if os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
    import numpy as np

    from shieldtorch import _core
else:
    _core = pytest.importorskip("shieldtorch._core")
    np = pytest.importorskip("numpy")
    if not hasattr(_core, "qwen2_gqa_positions"):
        pytest.skip("native module does not include absolute Qwen2 positions", allow_module_level=True)


def _positions(*values: int) -> np.ndarray:
    return np.array(values, dtype=np.int64)


def _activations(tokens: int = 7):
    rng = np.random.default_rng(42)
    return (
        rng.normal(size=(tokens, 6, 8)).astype(np.float32),
        rng.normal(size=(tokens, 2, 8)).astype(np.float32),
        rng.normal(size=(tokens, 2, 8)).astype(np.float32),
    )


def test_rope_applies_absolute_positions_to_physical_rows():
    x, _, _ = _activations()
    logical = _positions(4, 0, 6, 3, 5, 2, 1)
    expected = _core.qwen2_rope(x, 0, 1_000_000.0)[logical]
    np.testing.assert_array_equal(
        _core.qwen2_rope_positions(x[logical], logical, 1_000_000.0), expected
    )
    distant = _positions(2**31 - 1, 0, 1024)
    expected = np.concatenate([
        _core.qwen2_rope(x[row:row + 1], int(position), 10000.0)
        for row, position in enumerate(distant)
    ])
    np.testing.assert_array_equal(_core.qwen2_rope_positions(x[:3], distant, 10_000.0), expected)


def test_shuffled_kv_stays_in_physical_order_during_prefill_and_decode():
    q, k, v = _activations(tokens=11)
    theta = 1_000_000.0
    expected = _core.qwen2_gqa(
        _core.qwen2_rope(q, 0, theta), _core.qwen2_rope(k, 0, theta), v, 0
    )
    # Position zero is physically late, while the newest prompt K/V is
    # physically first; cache growth extends this exact order.
    prefix = _positions(6, 3, 5, 2, 4, 0, 1)
    prefill_q = _core.qwen2_rope_positions(q[prefix], prefix, theta)
    prefill_k = _core.qwen2_rope_positions(k[prefix], prefix, theta)
    cache = _core.Qwen2KVCache(1, 11, 2, 8)
    keys, values = cache.append(0, 0, prefill_k, v[prefix])
    np.testing.assert_array_equal(keys, prefill_k)
    np.testing.assert_array_equal(values, v[prefix])
    got = _core.qwen2_gqa_positions(prefill_q, keys, values, prefix, prefix)
    np.testing.assert_array_equal(got, expected[prefix])

    physical = prefix
    for position in range(prefix.size, q.shape[0]):
        index = slice(position, position + 1)
        current = _positions(position)
        decode_q = _core.qwen2_rope_positions(q[index], current, theta)
        decode_k = _core.qwen2_rope_positions(k[index], current, theta)
        keys, values = cache.append(0, position, decode_k, v[index])
        physical = np.concatenate((physical, current))
        got = _core.qwen2_gqa_positions(decode_q, keys, values, current, physical)
        np.testing.assert_array_equal(got, expected[index])
        np.testing.assert_array_equal(cache.view(0)[0][:prefix.size], prefill_k)


def test_unseen_future_rows_are_not_read_even_if_physically_first():
    q = np.array([[[1, 2], [3, 4]]], dtype=np.float32)
    k = np.array([[[np.nan, np.nan]], [[16, 20]], [[np.inf, np.inf]]], dtype=np.float32)
    v = np.array([[[np.nan, np.nan]], [[1, 2]], [[np.inf, np.inf]]], dtype=np.float32)
    result = _core.qwen2_gqa_positions(q, k, v, _positions(0), _positions(2, 0, 1))
    np.testing.assert_array_equal(result, [[[1, 2], [1, 2]]])


@pytest.mark.parametrize(
    "positions,error",
    [(_positions(1, 1, 2), "unique"), (_positions(0, -1, 5), "range"),
     (_positions(0, 1, 2**31), "range"), (_positions(0, 1), "one position"),
     (_positions(0, 1, 2)[None, :], "one-dimensional"),
     (np.arange(6, dtype=np.int64)[::2], "C-contiguous"),
     (np.ndarray((3,), dtype=np.int64, buffer=bytearray(25), offset=1), "aligned")],
)
def test_rope_positions_reject_invalid_geometry_or_ranges(positions, error):
    x, _, _ = _activations(tokens=3)
    with pytest.raises(ValueError, match=error):
        _core.qwen2_rope_positions(x, positions, 10000.0)


@pytest.mark.parametrize("dtype", [np.int32, np.uint64, np.float64, np.bool_])
def test_positions_require_exact_native_int64(dtype):
    q, k, v = _activations(tokens=3)
    ids = np.arange(3, dtype=np.int64).astype(dtype)
    with pytest.raises(TypeError, match="native-endian int64"):
        _core.qwen2_rope_positions(q, ids, 10000.0)
    with pytest.raises(TypeError, match="native-endian int64"):
        _core.qwen2_gqa_positions(q, k, v, ids, _positions(1, 0, 2))
    with pytest.raises(TypeError, match="native-endian int64"):
        _core.qwen2_gqa_positions(q, k, v, _positions(0, 1, 2), ids)


@pytest.mark.parametrize("keys", [_positions(2, 0, 0), _positions(2, -1, 1), _positions(3, 0, 1)])
def test_gqa_key_positions_must_cover_the_complete_prefix(keys):
    q, k, v = _activations(tokens=3)
    with pytest.raises(ValueError, match="permutation"):
        _core.qwen2_gqa_positions(q, k, v, _positions(0, 1, 2), keys)


@pytest.mark.parametrize(
    "queries,error",
    [(_positions(0, 1, 1), "unique"), (_positions(-1, 1, 2), "covered"),
     (_positions(3, 0, 1), "covered"), (_positions(2, 1), "one position")],
)
def test_gqa_query_positions_are_unique_and_covered_by_cache(queries, error):
    q, k, v = _activations(tokens=3)
    with pytest.raises(ValueError, match=error):
        _core.qwen2_gqa_positions(q, k, v, queries, _positions(2, 0, 1))


def test_empty_explicit_positions_return_owned_empty_arrays():
    q, k, v = _activations(tokens=3)
    rope = _core.qwen2_rope_positions(q[:0], _positions(), 10000.0)
    attn = _core.qwen2_gqa_positions(q[:0], k, v, _positions(), _positions(2, 0, 1))
    assert rope.shape == attn.shape == (0, 6, 8)
    assert rope.flags.owndata and attn.flags.owndata
