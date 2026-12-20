"""Portable native file I/O and numerical regression fixtures."""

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


def test_native_unicode_bundle_names_and_multichunk_reads(tmp_path):
    base = tmp_path / "модель 🌐"
    name = "веса/тензоры.bin"
    path = base / name
    path.parent.mkdir(parents=True)
    payload = (bytes(range(256)) * 4097) + b"\x00\r\n\xff"
    path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    _core.verify_bundle(os.fspath(base), [(name, len(payload), digest)])
    _core.verify_member(os.fspath(base), name, len(payload), digest)

    with pytest.raises(_core.BundleVerificationError, match="SHA-256"):
        _core.verify_member(os.fspath(base), name, len(payload), "00" * 32)
    with pytest.raises(FileNotFoundError):
        _core.verify_member(os.fspath(base), "веса/нет.bin", len(payload), digest)


def test_native_inventory_obeys_platform_case_contract(tmp_path):
    payload = b"source"
    (tmp_path / "Model.bin").write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    rows = [(name, len(payload), digest) for name in ("Model.bin", "model.bin")]
    if os.name == "nt":
        with pytest.raises(_core.BundleVerificationError, match="case-equivalent"):
            _core.verify_bundle(os.fspath(tmp_path), rows)
    else:
        (tmp_path / "model.bin").write_bytes(payload)
        _core.verify_bundle(os.fspath(tmp_path), rows)


def test_native_inventory_obeys_platform_component_contract(tmp_path):
    name = "com² .txt"
    payload = b"source"
    digest = hashlib.sha256(payload).hexdigest()
    if os.name == "nt":
        with pytest.raises(_core.BundleVerificationError, match="unsupported Windows bundle path"):
            _core.verify_member(os.fspath(tmp_path), name, len(payload), digest)
    else:
        (tmp_path / name).write_bytes(payload)
        _core.verify_member(os.fspath(tmp_path), name, len(payload), digest)


def test_native_unicode_arena_preserves_same_mixed_dtype_bytes(tmp_path):
    path = tmp_path / "веса ℝ.shield"
    tensors = (np.array([0.75], dtype=np.float16), np.array([3.5, -2.0], dtype=np.float32))
    expected = b"".join(t.tobytes() for t in tensors)
    # Accept both the Unicode path-like object and os.fsencode() form.
    entries = _core.write_shield_arena(path, tensors)
    assert path.read_bytes() == expected
    arena = _core.load_shield_arena(os.fsencode(path), entries, len(expected), hashlib.sha256(expected).hexdigest())
    for i, tensor in enumerate(tensors):
        np.testing.assert_array_equal(arena.tensor(i), tensor)
    with pytest.raises(FileExistsError):
        _core.write_shield_arena(path, tensors)


def test_native_input_basis_matches_published_profile_golden_values():
    # This fixture was produced by v3's Linux/OpenSSL implementation. A Windows
    # provider must derive the same coordinates for an existing .shield bundle.
    key = bytes(range(32))
    digest = hashlib.sha256(b"example prepack source manifest").hexdigest()
    source = np.array([[0.5, -1.25, 2.0, 4.0, 5.25], [0.1, 0.2, 0.3, 0.4, 0.5]], dtype=np.float32)
    expected = np.array([[-1.3014829, 3.9835465, 4.2292314, 3.6981213, 0.5],
                         [0.19482468, 0.40254608, 0.49950707, 0.30082005, 0.1]], dtype=np.float32)
    np.testing.assert_allclose(_core.InputBasis(5, key, digest, 7).apply(source), expected, rtol=0, atol=1e-6)
