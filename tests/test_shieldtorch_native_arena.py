"""Functional tests for the compiled flat FP32 arena and its packing CLI."""

from __future__ import annotations

import hashlib
import importlib.machinery
import json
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

from shieldtorch.arena import ArenaManifest
from shieldtorch.manifest import BundleManifest


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safetensors_numpy():
    if os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
        from safetensors import numpy as backend

        return backend
    return pytest.importorskip("safetensors.numpy")


@pytest.fixture
def tensors():
    return (
        np.array([0.75, -1.5], dtype=np.float32),
        np.array([0.5, 1.25, 2.0], dtype=np.float32),
        np.array([[0.5, 1.25, -0.75], [2.0, -0.25, 1.5]], dtype=np.float32),
    )


def test_native_arena_exact_offsets_and_headerless_bytes(tmp_path: Path, tensors) -> None:
    assert _core.__spec__.origin.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES))
    path = tmp_path / "weights.shield"
    entries = _core.write_shield_arena(path, tensors)
    assert entries == [
        {"slot": 0, "offset": 0, "exact_byte_size": 8, "shape": [2]},
        {"slot": 1, "offset": 8, "exact_byte_size": 12, "shape": [3]},
        {"slot": 2, "offset": 20, "exact_byte_size": 24, "shape": [2, 3]},
    ]
    expected_bytes = b"".join(arr.astype("<f4", copy=False).tobytes() for arr in tensors)
    assert len(expected_bytes) == 44
    assert path.read_bytes() == expected_bytes
    arena = _core.load_shield_arena(path, entries, len(expected_bytes), _sha(expected_bytes))
    assert (arena.tensor_count, arena.exact_byte_size) == (3, 44)
    for slot, expected in enumerate(tensors):
        stored = arena.tensor(slot)
        assert stored.dtype == np.dtype("float32")
        assert stored.flags.c_contiguous and not stored.flags.writeable
        np.testing.assert_array_equal(stored, expected)


def test_native_arena_repeat_and_owned_read_only_views(tmp_path: Path, tensors) -> None:
    first, second = tmp_path / "first.shield", tmp_path / "second.shield"
    entries = _core.write_shield_arena(first, tensors)
    assert _core.write_shield_arena(second, tensors) == entries
    raw = first.read_bytes()
    assert second.read_bytes() == raw
    arena = _core.load_shield_arena(first, entries, len(raw), _sha(raw))
    view = arena.tensor(2)
    del arena
    first.unlink()
    np.testing.assert_array_equal(view, tensors[2])
    with pytest.raises(ValueError):
        view[0, 0] = 3.0
    with pytest.raises(FileExistsError):
        _core.write_shield_arena(second, tensors)
    assert second.read_bytes() == raw


def test_arena_manifest_canonical_metadata_and_native_load(tmp_path: Path, tensors) -> None:
    target = tmp_path / "weights.shield"
    entries = _core.write_shield_arena(target, tensors)
    raw = target.read_bytes()
    manifest = ArenaManifest.from_native_entries(target.name, len(raw), _sha(raw), entries)
    restored = ArenaManifest.from_bytes(manifest.to_bytes())
    assert restored == manifest
    assert restored.to_bytes() == manifest.to_bytes()
    meta = json.loads(restored.to_bytes())
    assert meta["exact_byte_size"] == target.stat().st_size
    assert meta["sha256"] == _sha(raw)
    assert meta["arena_file"] == target.name
    assert [entry["slot"] for entry in meta["tensors"]] == [0, 1, 2]
    np.testing.assert_array_equal(restored.load(tmp_path).tensor(2), tensors[2])


@pytest.mark.parametrize(
    "kind", ["file size", "file checksum", "slot shape", "missing file", "slot out of range"]
)
def test_native_arena_reports_ordinary_input_errors(tmp_path: Path, tensors, kind: str) -> None:
    path = tmp_path / "weights.shield"
    entries = _core.write_shield_arena(path, tensors)
    raw = path.read_bytes()
    digest = _sha(raw)
    if kind == "file size":
        with pytest.raises(ValueError):
            _core.load_shield_arena(path, entries, len(raw) + 4, digest)
    elif kind == "file checksum":
        with pytest.raises(ValueError, match="SHA-256"):
            _core.load_shield_arena(path, entries, len(raw), _sha(b"unrelated file"))
    elif kind == "slot shape":
        entries[2]["shape"] = [3, 3]
        with pytest.raises(ValueError):
            _core.load_shield_arena(path, entries, len(raw), digest)
    elif kind == "missing file":
        with pytest.raises(FileNotFoundError):
            _core.load_shield_arena(tmp_path / "missing.shield", entries, len(raw), digest)
    else:
        arena = _core.load_shield_arena(path, entries, len(raw), digest)
        with pytest.raises(IndexError):
            arena.tensor(len(entries))


def _pack_cli(
    source: Path, target: Path, manifest_file: Path, *flags: str, as_script: bool = False
) -> None:
    entrypoint = (
        [str(Path(__file__).resolve().parents[1] / "scripts" / "pack_weights.py")]
        if as_script else ["-m", "shieldtorch.pack_weights"]
    )
    completed = subprocess.run(
        [
            sys.executable, "-B", *entrypoint, str(source),
            "--output", str(target), "--manifest", str(manifest_file), *flags,
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.parametrize("as_script", [False, True])
def test_safetensors_cli_packs_numeric_slots_in_sorted_order(
    tmp_path: Path, tensors, as_script: bool,
) -> None:
    safe = _safetensors_numpy()
    source = tmp_path / "source.safetensors"
    safe.save_file(
        {"z_weight": tensors[2].astype("float16"), "a_bias": tensors[0], "m_norm": tensors[1]}, source
    )
    target, metadata = tmp_path / "weights.shield", tmp_path / "arena.json"
    _pack_cli(source, target, metadata, as_script=as_script)
    raw = target.read_bytes()
    assert raw == b"".join(arr.astype("<f4", copy=False).tobytes() for arr in tensors)
    for old_name in (b"z_weight", b"a_bias", b"m_norm"):
        assert old_name not in raw and old_name not in metadata.read_bytes()
    arena = ArenaManifest.from_bytes(metadata.read_bytes()).load(tmp_path)
    for slot, expected in enumerate(tensors):
        np.testing.assert_array_equal(arena.tensor(slot), expected)


def test_trusted_torch_bin_cli_packs_tensor_only_fixture(tmp_path: Path, tensors) -> None:
    import torch

    source = tmp_path / "source.bin"
    torch.save({"norm": torch.from_numpy(tensors[1]), "bias": torch.from_numpy(tensors[0])}, source)
    target, metadata = tmp_path / "weights.shield", tmp_path / "arena.json"
    _pack_cli(source, target, metadata, "--trusted-bin")
    arena = ArenaManifest.from_bytes(metadata.read_bytes()).load(tmp_path)
    np.testing.assert_array_equal(arena.tensor(0), tensors[0])
    np.testing.assert_array_equal(arena.tensor(1), tensors[1])


def test_keyed_round_trip_and_rmsnorm_use_native_runtime_without_torch(
    tmp_path: Path, tensors,
) -> None:
    import torch

    safe = _safetensors_numpy()
    source = tmp_path / "model.safetensors"
    safe.save_file({"z_weight": tensors[2], "a_bias": tensors[0], "m_norm": tensors[1]}, source)
    # A synthetic operator-controlled input bundle and key, not application secrets.
    bundle = BundleManifest.from_root(tmp_path, [source.name])
    source_digest = _sha(bundle.to_bytes())
    key_path = tmp_path / "fixture.key"
    key_path.write_bytes(bytes(range(32)))
    key_path.chmod(0o600)
    target, metadata = tmp_path / "model.shield", tmp_path / "arena.json"
    _pack_cli(
        source, target, metadata, "--linear", "z_weight",
        "--basis-key-file", str(key_path), "--basis-source-sha256", source_digest,
    )
    archived = ArenaManifest.from_bytes(metadata.read_bytes())
    assert archived.basis_source_sha256 == source_digest
    assert archived.tensor_entry(2).basis == "cayley-v1"
    assert archived.tensor_entry(0).basis == "none"

    output_path = tmp_path / "native-output.json"
    bundle_manifest_path = tmp_path / "bundle.json"
    bundle_manifest_path.write_bytes(
        BundleManifest.from_root(tmp_path, [target.name, metadata.name]).to_bytes()
    )
    program = """
import json
import sys
from pathlib import Path

class ForbidTorch:
    def find_spec(self, name, path=None, target=None):
        if name == 'torch' or name.startswith('torch.'):
            raise AssertionError('native arena runtime attempted to import Torch')

sys.meta_path.insert(0, ForbidTorch())
import numpy as np
from shieldtorch.arena import ArenaManifest
from shieldtorch.bundle import BundleGate
from shieldtorch.manifest import BundleManifest
from shieldtorch.native_runtime import NativeRuntime

root = Path(sys.argv[1])
manifest = ArenaManifest.from_bytes((root / 'arena.json').read_bytes())
x = np.array([[2.0, -1.0, 0.25], [-0.5, 3.0, 1.25]], dtype=np.float32)
key = (root / 'fixture.key').read_bytes()
plain = NativeRuntime.from_manifest(root, manifest, key=key)
gate = BundleGate(root, BundleManifest.from_bytes((root / 'bundle.json').read_bytes()))
gate.initialize(lambda bundle: NativeRuntime.from_bundle(bundle, 'arena.json', key=key))
assert gate.ready
runtime = gate.payload
y = runtime.linear(2, 0)(x)
norm = runtime.rmsnorm(1, 1e-5)(x)
np.testing.assert_array_equal(y, plain.linear(2, 0)(x))
np.testing.assert_array_equal(norm, plain.rmsnorm(1, 1e-5)(x))
assert 'torch' not in sys.modules
(root / 'native-output.json').write_text(json.dumps({'linear': y.tolist(), 'norm': norm.tolist()}))
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", program, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    outputs = json.loads(output_path.read_text(encoding="utf-8"))
    x = np.array([[2.0, -1.0, 0.25], [-0.5, 3.0, 1.25]], dtype=np.float32)
    expected = x @ tensors[2].T + tensors[0]
    np.testing.assert_allclose(outputs["linear"], expected, rtol=2e-6, atol=2e-6)
    assert torch.allclose(
        torch.tensor(outputs["linear"]),
        torch.nn.functional.linear(torch.from_numpy(x), torch.from_numpy(tensors[2]),
                                   torch.from_numpy(tensors[0])),
        rtol=2e-6, atol=2e-6,
    )
    x64 = x.astype("float64")
    norm_expected = x64 * tensors[1] / np.sqrt(np.mean(x64**2, axis=-1, keepdims=True) + 1e-5)
    np.testing.assert_allclose(outputs["norm"], norm_expected, rtol=2e-6, atol=2e-6)
