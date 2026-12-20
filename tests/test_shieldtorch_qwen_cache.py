"""Functional tests for the Torch-independent Qwen2 KV-cache."""

from __future__ import annotations

import gc
import os

import pytest

if os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
    import numpy as np

    from shieldtorch import _core
else:
    _core = pytest.importorskip("shieldtorch._core")
    np = pytest.importorskip("numpy")
    if not hasattr(_core, "Qwen2KVCache"):
        pytest.skip("native module does not include Qwen2 KV-cache", allow_module_level=True)


def _chunk(count: int, offset: int = 0) -> np.ndarray:
    return np.arange(offset, offset + count * 2 * 4, dtype=np.float32).reshape(count, 2, 4)


def test_prefill_and_incremental_decode_match_numpy_concatenation() -> None:
    cache = _core.Qwen2KVCache(2, 6, 2, 4)
    k = _chunk(6)
    v = _chunk(6, offset=100)
    first_k, first_v = cache.append(0, 0, k[:2], v[:2])
    assert first_k.shape == first_v.shape == (2, 2, 4)
    for token in range(2, 6):
        stored_k, stored_v = cache.append(0, token, k[token:token + 1], v[token:token + 1])
        assert stored_k.dtype == stored_v.dtype == np.dtype(np.float32)
        assert stored_k.flags.c_contiguous and stored_v.flags.c_contiguous
        np.testing.assert_array_equal(stored_k, k[:token + 1])
        np.testing.assert_array_equal(stored_v, v[:token + 1])
    np.testing.assert_array_equal(first_k, k[:2])
    np.testing.assert_array_equal(first_v, v[:2])
    assert cache.length(0) == 6 and cache.length(1) == 0


def test_each_layer_has_an_independent_position() -> None:
    cache = _core.Qwen2KVCache(2, 8, 2, 4)
    k = _chunk(3)
    v = _chunk(3, offset=100)
    cache.append(1, 0, k, v)
    cache.append(0, 0, v[:1], k[:1])
    cache.append(1, 3, v[:1], k[:1])
    assert (cache.length(0), cache.length(1)) == (1, 4)
    np.testing.assert_array_equal(cache.view(0)[0], v[:1])
    np.testing.assert_array_equal(cache.view(1)[0], np.concatenate((k, v[:1])))


def test_readonly_prefix_pins_cache_and_owns_copied_tensor_values() -> None:
    cache = _core.Qwen2KVCache(1, 4, 2, 4)
    k, v = _chunk(2), _chunk(2, offset=100)
    prefix_k, prefix_v = cache.append(0, 0, k, v)
    for array in (prefix_k, prefix_v):
        assert array.base is cache
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array.setflags(write=True)
    k[:] = 0.0
    v[:] = 0.0
    del cache, k, v
    gc.collect()
    np.testing.assert_array_equal(prefix_k, _chunk(2))
    np.testing.assert_array_equal(prefix_v, _chunk(2, offset=100))


def test_empty_initial_view_and_empty_append() -> None:
    cache = _core.Qwen2KVCache(1, 4, 2, 4)
    empty = _chunk(0)
    for k, v in (cache.view(0), cache.append(0, 0, empty, empty)):
        assert k.shape == v.shape == (0, 2, 4)
        assert k.base is cache and v.base is cache
        assert not k.flags.writeable and not v.flags.writeable
    assert cache.length(0) == 0
    cache.append(0, 0, _chunk(1), _chunk(1, offset=100))
    np.testing.assert_array_equal(cache.append(0, 1, empty, empty)[0], _chunk(1))
    assert cache.length(0) == 1


def test_bad_append_has_no_effect_and_can_be_retried() -> None:
    cache = _core.Qwen2KVCache(1, 3, 2, 4)
    k, v = _chunk(3), _chunk(3, offset=100)
    cache.append(0, 0, k[:1], v[:1])
    with pytest.raises(ValueError, match="position"):
        cache.append(0, 0, k[1:2], v[1:2])
    with pytest.raises(ValueError, match="position"):
        cache.append(0, 2, k[1:2], v[1:2])
    with pytest.raises(ValueError, match="same token count"):
        cache.append(0, 1, k[1:], v[1:2])
    with pytest.raises(ValueError, match="capacity"):
        cache.append(0, 1, k, v)
    assert cache.length(0) == 1
    np.testing.assert_array_equal(cache.view(0)[0], k[:1])
    np.testing.assert_array_equal(cache.view(0)[1], v[:1])
    actual_k, actual_v = cache.append(0, 1, k[1:], v[1:])
    np.testing.assert_array_equal(actual_k, k)
    np.testing.assert_array_equal(actual_v, v)


def test_input_array_contract() -> None:
    cache = _core.Qwen2KVCache(1, 4, 2, 4)
    k, v = _chunk(1), _chunk(1, offset=100)
    with pytest.raises(TypeError, match="float32"):
        cache.append(0, 0, k.astype(np.float64), v)
    with pytest.raises(TypeError):
        cache.append(0, 0, k.tolist(), v)
    with pytest.raises(ValueError, match="shape"):
        cache.append(0, 0, k.reshape(1, 1, 8), v)
    with pytest.raises(ValueError, match="C-contiguous"):
        cache.append(0, 0, np.zeros((1, 2, 8), dtype=np.float32)[..., ::2], v)
    misaligned = np.ndarray(k.shape, dtype=np.float32, buffer=bytearray(k.nbytes + 1), offset=1)
    with pytest.raises(ValueError, match="aligned"):
        cache.append(0, 0, misaligned, v)
    assert cache.length(0) == 0


@pytest.mark.parametrize("layer", [-1, 1, 2**80])
def test_unavailable_layers(layer: int) -> None:
    cache = _core.Qwen2KVCache(1, 4, 2, 4)
    with pytest.raises(IndexError, match="layer"):
        cache.length(layer)
    with pytest.raises(IndexError, match="layer"):
        cache.view(layer)
    with pytest.raises(IndexError, match="layer"):
        cache.append(layer, 0, _chunk(1), _chunk(1))


def test_constructor_and_position_ranges() -> None:
    with pytest.raises(ValueError, match="capacity"):
        _core.Qwen2KVCache(1024, 1 << 20, 4096, 4096)
    for args in ((0, 4, 2, 4), (1, 0, 2, 4), (1, 4, 0, 4), (1, 4, 2, -1)):
        with pytest.raises(ValueError):
            _core.Qwen2KVCache(*args)
    with pytest.raises(TypeError, match="max_tokens"):
        _core.Qwen2KVCache(1, True, 2, 4)
    cache = _core.Qwen2KVCache(1, 4, 2, 4)
    with pytest.raises(TypeError, match="layer"):
        cache.view(True)
    with pytest.raises(TypeError, match="position"):
        cache.append(0, True, _chunk(1), _chunk(1))
    with pytest.raises(ValueError, match="position"):
        cache.append(0, 2**80, _chunk(1), _chunk(1))
