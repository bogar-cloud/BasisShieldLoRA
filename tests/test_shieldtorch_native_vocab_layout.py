"""Compatibility vectors for the native vocabulary row format."""

import hashlib
import os

import pytest

if os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
    import numpy as np

    from shieldtorch import _core
else:
    _core = pytest.importorskip("shieldtorch._core")
    np = pytest.importorskip("numpy")


_KEY = bytes(range(32))  # Public, deterministic format fixture.
_DIGEST = hashlib.sha256(b"example trusted source manifest\n").hexdigest()


def test_native_vocab_format_golden_vector():
    tau = _core._qwen2_vocab_permutation(17, _KEY, _DIGEST)
    np.testing.assert_array_equal(tau, [1, 8, 12, 15, 7, 4, 5, 14, 6, 10, 2, 0, 11, 16, 13, 3, 9])
    assert _core._qwen2_vocab_key_tag(17, _KEY, _DIGEST) == (
        "a8d33a491b4a6ab730f1add270a762c045c86284a6971c8f69dfe01382fd7deb"
    )
    assert tau.shape == (17,)
    assert tau.dtype == np.dtype(np.int64)
    assert tau.flags.c_contiguous
    assert not tau.flags.writeable


@pytest.mark.parametrize("size", [1, 2, 257, 151_936])
def test_native_vocab_layout_is_a_deterministic_row_bijection(size):
    tau = _core._qwen2_vocab_permutation(size, _KEY, _DIGEST)
    np.testing.assert_array_equal(tau, _core._qwen2_vocab_permutation(size, _KEY, _DIGEST))
    np.testing.assert_array_equal(np.sort(tau), np.arange(size))
    original_rows = np.arange(size, dtype=np.int64)
    packed_rows = np.empty_like(original_rows)
    packed_rows[tau] = original_rows
    np.testing.assert_array_equal(packed_rows[tau], original_rows)


@pytest.mark.parametrize("helper", ["_qwen2_vocab_permutation", "_qwen2_vocab_key_tag"])
@pytest.mark.parametrize(
    ("inputs", "failure", "message"),
    [
        ((True, _KEY, _DIGEST), TypeError, "vocab_size.*int"),
        ((0, _KEY, _DIGEST), ValueError, "vocab_size must be between"),
        ((1_048_577, _KEY, _DIGEST), ValueError, "vocab_size must be between"),
        ((4, bytearray(_KEY), _DIGEST), TypeError, "raw bytes"),
        ((4, b"short", _DIGEST), ValueError, "32 and 4096"),
        ((4, _KEY, _DIGEST.upper()), ValueError, "lowercase SHA-256"),
        ((4, _KEY, _DIGEST.encode()), TypeError, "source_digest_hex.*str"),
    ],
)
def test_native_vocab_layout_rejects_malformed_inputs(helper, inputs, failure, message):
    with pytest.raises(failure, match=message):
        getattr(_core, helper)(*inputs)


def test_native_cpu_vocab_layout_owns_its_map_and_restores_logical_columns():
    mapping = np.array([3, 0, 2, 1], dtype=np.int64)
    layout = _core._Qwen2VocabularyLayout(mapping, 4)
    mapping[:] = 0  # Mutating the caller's array must not change the native copy.
    ids = np.array([3, 0, 1, 0, 2], dtype=np.int64)
    ids.flags.writeable = False
    logits = np.array([[10, 11, 12, 13], [-0.0, 1.5, 1.25, 1.75]], dtype=np.float32)
    logits.flags.writeable = False

    mapped = layout.map_ids(ids)
    restored = layout.restore_logits(logits)
    assert mapped.dtype == np.int64 and mapped.flags.c_contiguous
    assert restored.dtype == np.float32 and restored.flags.c_contiguous
    np.testing.assert_array_equal(mapped, [1, 3, 0, 3, 2])
    np.testing.assert_array_equal(restored.view(np.uint32), logits[:, [3, 0, 2, 1]].view(np.uint32))
    assert layout.map_ids(np.empty(0, dtype=np.int64)).shape == (0,)
    assert layout.restore_logits(np.empty((0, 4), dtype=np.float32)).shape == (0, 4)


@pytest.mark.parametrize(
    ("map_factory", "failure", "message"),
    [
        (lambda: [0, 1, 2, 3], TypeError, "incompatible .* arguments"),
        (lambda: np.arange(4, dtype=np.int32), TypeError, "native-endian int64"),
        (lambda: np.arange(4, dtype=np.dtype(np.int64).newbyteorder("S")), TypeError, "native-endian int64"),
        (lambda: np.arange(8, dtype=np.int64)[::2], ValueError, "C-contiguous"),
        (lambda: np.arange(4, dtype=np.int64).reshape(2, 2), ValueError, "one-dimensional"),
        (lambda: np.arange(3, dtype=np.int64), ValueError, "vocab_size entries"),
        (lambda: np.array([0, 1, 1, 3], dtype=np.int64), ValueError, "bijection"),
        (lambda: np.array([0, 1, 2, -1], dtype=np.int64), ValueError, "bijection"),
        (lambda: np.array([0, 1, 2, 4], dtype=np.int64), ValueError, "bijection"),
        (lambda: np.ndarray((4,), dtype=np.int64, buffer=bytearray(33), offset=1), ValueError, "aligned"),
    ],
)
def test_native_cpu_vocab_layout_rejects_bad_maps(map_factory, failure, message):
    with pytest.raises(failure, match=message):
        _core._Qwen2VocabularyLayout(map_factory(), 4)


def test_native_cpu_vocab_layout_validates_each_operation():
    layout = _core._Qwen2VocabularyLayout(np.array([2, 0, 1], dtype=np.int64), 3)
    with pytest.raises(TypeError, match="native-endian int64"):
        layout.map_ids(np.array([1], dtype=np.uint64))
    with pytest.raises(ValueError, match="C-contiguous"):
        layout.map_ids(np.arange(6, dtype=np.int64)[::2])
    with pytest.raises(ValueError, match="one-dimensional"):
        layout.map_ids(np.array([[1]], dtype=np.int64))
    for value in (-1, 3):
        with pytest.raises(ValueError, match="outside the vocabulary"):
            layout.map_ids(np.array([value], dtype=np.int64))
    with pytest.raises(TypeError, match="native-endian float32"):
        layout.restore_logits(np.zeros((1, 3), dtype=np.float64))
    with pytest.raises(ValueError, match="C-contiguous"):
        layout.restore_logits(np.zeros((2, 6), dtype=np.float32)[:, ::2])
    with pytest.raises(ValueError, match="shape"):
        layout.restore_logits(np.zeros(3, dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        layout.restore_logits(np.zeros((1, 2), dtype=np.float32))
