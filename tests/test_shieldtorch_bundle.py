"""Functional bundle schema, filesystem validation, and readiness tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from shieldtorch.bundle import BundleGate, BundleState, BundleStateError
from shieldtorch.manifest import BundleIntegrityError, BundleManifest, BundleManifestError


@pytest.fixture
def bundle_files(tmp_path: Path) -> dict[str, bytes]:
    files = {
        "config.json": '{"model":"учебная"}\r\n'.encode(),
        "weights/model-00001-of-00002.safetensors": b"synthetic shard\x00\x01",
        "weights/model-00002-of-00002.safetensors": b"synthetic shard\x00\x02",
        "shieldtorch/entry.py": b"def ordinary():\n    return 17\n",
    }
    for name, body in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    return files


def test_manifest_round_trip_is_canonical_and_counts_exact_file_bytes(
    tmp_path: Path, bundle_files: dict[str, bytes],
) -> None:
    manifest = BundleManifest.from_root(tmp_path, bundle_files)
    assert manifest.schema_version == 1
    assert manifest.to_bytes() == BundleManifest.from_root(
        tmp_path, reversed(tuple(bundle_files))
    ).to_bytes()
    assert manifest == BundleManifest.from_bytes(manifest.to_bytes())
    assert [entry.path for entry in manifest.files] == sorted(bundle_files)
    for entry in manifest.files:
        assert entry.exact_byte_size == len(bundle_files[entry.path])
        assert entry.sha256 == hashlib.sha256(bundle_files[entry.path]).hexdigest()
    manifest.verify(tmp_path, required_paths=tuple(bundle_files))


def test_gate_calls_initializer_only_after_all_files_are_verified(
    tmp_path: Path, bundle_files: dict[str, bytes],
) -> None:
    manifest = BundleManifest.from_root(tmp_path, bundle_files)
    gate = BundleGate(tmp_path, manifest, required_paths=tuple(bundle_files))
    assert gate.state is BundleState.NEW
    assert not gate.ready
    with pytest.raises(BundleStateError):
        _ = gate.payload
    (tmp_path / "not-listed.txt").write_text("ordinary unrelated file")

    def initialize(verified):
        assert gate.state is BundleState.VERIFIED
        assert not gate.ready
        assert verified.path("config.json").read_bytes() == bundle_files["config.json"]
        return {"config": verified.path("config.json").name}

    gate.initialize(initialize)
    assert gate.state is BundleState.READY
    assert gate.ready
    assert gate.payload == {"config": "config.json"}


@pytest.mark.parametrize(
    "missing",
    ["config.json", "weights/model-00002-of-00002.safetensors", "shieldtorch/entry.py"],
)
def test_missing_required_member_fails_before_initialization(
    tmp_path: Path, bundle_files: dict[str, bytes], missing: str,
) -> None:
    manifest = BundleManifest.from_root(tmp_path, bundle_files)
    (tmp_path / missing).unlink()
    gate = BundleGate(tmp_path, manifest, required_paths=tuple(bundle_files))
    initializer = Mock()
    with pytest.raises(FileNotFoundError):
        gate.initialize(initializer)
    initializer.assert_not_called()
    assert gate.state is BundleState.FAILED
    assert not gate.ready
    with pytest.raises(BundleStateError):
        _ = gate.payload


def test_manifest_creation_requires_every_input_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        BundleManifest.from_root(tmp_path, ["absent.cfg"])


@pytest.mark.parametrize("field,bad_value", [("exact_byte_size", 0), ("sha256", "0" * 64)])
def test_wrong_file_metadata_fails_before_initialization(
    tmp_path: Path, bundle_files: dict[str, bytes], field: str, bad_value: int | str,
) -> None:
    expected = BundleManifest.from_root(tmp_path, bundle_files)
    metadata = json.loads(expected.to_bytes())
    config = next(entry for entry in metadata["files"] if entry["path"] == "config.json")
    config[field] = bad_value
    manifest = BundleManifest.from_bytes(json.dumps(metadata).encode())
    gate = BundleGate(tmp_path, manifest, required_paths=tuple(bundle_files))
    initializer = Mock()
    with pytest.raises(BundleIntegrityError):
        gate.initialize(initializer)
    initializer.assert_not_called()
    assert gate.state is BundleState.FAILED
    assert not gate.ready


def test_incomplete_inventory_is_rejected_by_exact_required_paths(
    tmp_path: Path, bundle_files: dict[str, bytes],
) -> None:
    manifest = BundleManifest.from_root(tmp_path, ["config.json"])
    gate = BundleGate(tmp_path, manifest, required_paths=tuple(bundle_files))
    initializer = Mock()
    with pytest.raises(BundleManifestError):
        gate.initialize(initializer)
    initializer.assert_not_called()
    assert gate.state is BundleState.FAILED
    assert not gate.ready


@pytest.mark.parametrize(
    "payload",
    [
        b"{}",
        b'{"schema_version": 2, "files": []}',
        b'{"schema_version": 1, "schema_version": 1, "files": []}',
        b'{"schema_version": 1, "files": [], "extra": null}',
    ],
)
def test_invalid_manifest_shape_is_explicit_value_error(payload: bytes) -> None:
    with pytest.raises(BundleManifestError):
        BundleManifest.from_bytes(payload)


@pytest.mark.parametrize(
    "field,value",
    [("exact_byte_size", True), ("exact_byte_size", -1), ("sha256", "not-a-digest"), ("path", ".")],
)
def test_invalid_manifest_member_field_rejected(field: str, value: object) -> None:
    entry = {"path": "config.json", "exact_byte_size": 0, "sha256": "0" * 64}
    entry[field] = value
    with pytest.raises(BundleManifestError):
        BundleManifest.from_bytes(json.dumps({"schema_version": 1, "files": [entry]}).encode())


def test_duplicate_member_name_rejected() -> None:
    entry = {"path": "config.json", "exact_byte_size": 0, "sha256": "0" * 64}
    with pytest.raises(BundleManifestError):
        BundleManifest.from_bytes(json.dumps({"schema_version": 1, "files": [entry, entry]}).encode())


def test_signed_gate_accepts_trusted_ephemeral_fixture(
    tmp_path: Path, bundle_files: dict[str, bytes],
) -> None:
    manifest = BundleManifest.from_root(tmp_path, bundle_files)
    key = Ed25519PrivateKey.generate()
    exact_bytes = manifest.to_bytes()
    gate = BundleGate.from_signed(
        tmp_path, exact_bytes, key.sign(exact_bytes), key.public_key().public_bytes_raw(),
        required_paths=tuple(bundle_files),
    )
    initializer = Mock(return_value=17)
    assert not gate.ready
    gate.initialize(initializer)
    initializer.assert_called_once()
    assert gate.ready
    assert gate.payload == 17


def test_signed_gate_refuses_signature_with_invalid_format(
    tmp_path: Path, bundle_files: dict[str, bytes],
) -> None:
    manifest = BundleManifest.from_root(tmp_path, bundle_files)
    key = Ed25519PrivateKey.generate()
    with pytest.raises(ValueError, match="signature"):
        BundleGate.from_signed(
            tmp_path, manifest.to_bytes(), b"", key.public_key().public_bytes_raw(),
            required_paths=tuple(bundle_files),
        )
