"""Functional tests for the little-endian mixed floating-point arena."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

if os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
    import numpy as np

    from shieldtorch import _core
else:
    np = pytest.importorskip("numpy")
    _core = pytest.importorskip("shieldtorch._core")

from shieldtorch.arena import ArenaManifest, ArenaManifestError, ArenaTensor


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def test_mixed_arena_preserves_bytes_and_aligned_owned_views(tmp_path: Path) -> None:
    path = tmp_path / "weights.shield"
    original = (
        np.array(-0.0, dtype=np.float16),
        np.array([[10.25, -2.0], [3.0, 0.75]], dtype=np.float32),
        np.array([2**-24, 1.5, -12.0], dtype=np.float16),
    )
    expected_raw = b"".join(arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes() for arr in original)
    entries = _core.write_shield_arena(path, original)
    assert entries == [
        {"slot": 0, "offset": 0, "exact_byte_size": 2, "shape": [], "dtype": "float16"},
        {"slot": 1, "offset": 2, "exact_byte_size": 16, "shape": [2, 2]},
        {"slot": 2, "offset": 18, "exact_byte_size": 6, "shape": [3], "dtype": "float16"},
    ]
    assert path.read_bytes() == expected_raw
    manifest = ArenaManifest.from_native_entries(path.name, len(expected_raw), _digest(expected_raw), entries)
    decoded = ArenaManifest.from_bytes(manifest.to_bytes())
    assert decoded == manifest
    arena = decoded.load(tmp_path)
    assert arena.exact_byte_size == 24 and len(arena) == 3
    views = tuple(arena.tensor(slot) for slot in range(len(original)))
    # The FP32 slot begins at byte 2 in the file but not in a misaligned NumPy
    # array. Storage belongs to the validated arena, not the file path.
    del arena
    path.unlink()
    for view, expected in zip(views, original, strict=True):
        assert view.dtype == expected.dtype and view.shape == expected.shape
        assert view.flags.aligned and view.flags.c_contiguous and not view.flags.writeable
        assert view.tobytes() == expected.tobytes()
        with pytest.raises(ValueError):
            view.setflags(write=True)


def test_half_only_arena_may_have_two_byte_total(tmp_path: Path) -> None:
    file = tmp_path / "scalar.shield"
    expected = np.array(1.5, dtype=np.float16)
    metadata = _core.write_shield_arena(file, [expected])
    raw = file.read_bytes()
    assert len(raw) == 2
    result = ArenaManifest.from_native_entries(file.name, 2, _digest(raw), metadata).load(tmp_path)
    assert result.exact_byte_size == 2
    assert result.tensor(0).dtype == np.float16
    np.testing.assert_array_equal(result.tensor(0), expected)


def test_reader_rejects_missing_file_and_incompatible_size_metadata(tmp_path: Path) -> None:
    path = tmp_path / "weights.shield"
    tensor = np.array([1.0, 2.0, -3.0], dtype=np.float16)
    raw = tensor.tobytes()
    metadata = {"slot": 0, "offset": 0, "exact_byte_size": 6, "shape": [3], "dtype": "float16"}
    manifest = ArenaManifest.from_native_entries(path.name, len(raw), _digest(raw), [metadata])
    with pytest.raises(FileNotFoundError):
        manifest.load(tmp_path)
    _core.write_shield_arena(path, [tensor])
    with pytest.raises(ArenaManifestError, match="shape does not match exact_byte_size"):
        ArenaTensor(**{**metadata, "shape": [2]})
    with pytest.raises(ValueError, match="contiguous"):
        _core.load_shield_arena(path, [{**metadata, "dtype": "float32"}], len(raw), _digest(raw))
    with pytest.raises(ValueError, match="exact_byte_size does not match"):
        wrong_size = {**metadata, "exact_byte_size": 4, "shape": [2]}
        _core.load_shield_arena(path, [wrong_size], 4, _digest(raw[:4]))


def test_mixed_arena_streams_all_slots_and_verifies_one_digest(tmp_path: Path) -> None:
    path = tmp_path / "larger.shield"
    half = np.resize(np.array([1.0, 2.5, -1.5], dtype=np.float16), 1_048_577)
    single = np.array([[3.0, -4.0]], dtype=np.float32)
    raw = half.tobytes() + single.tobytes()
    entries = _core.write_shield_arena(path, [half, single])
    arena = _core.load_shield_arena(path, entries, len(raw), _digest(raw))
    np.testing.assert_array_equal(arena.tensor(0), half)
    np.testing.assert_array_equal(arena.tensor(1), single)
    with pytest.raises(ValueError, match="SHA-256"):
        _core.load_shield_arena(path, entries, len(raw), _digest(b"different ordinary fixture"))


def test_writer_rejects_non_native_half_dtype(tmp_path: Path) -> None:
    path = tmp_path / "foreign.shield"
    array = np.array([1.0, 3.0], dtype=">f2")
    with pytest.raises(TypeError, match="native-endian float16 or float32"):
        _core.write_shield_arena(path, [array])
    assert not path.exists()
