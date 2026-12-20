"""Release artifact correctness tests with synthetic bytes and ephemeral test keys."""
from __future__ import annotations

import hashlib
import json
from dataclasses import FrozenInstanceError

import pytest

ed25519 = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519")

from experiments.v2_hash_chain.release_artifact import (
    MAX_MANIFEST_BYTES,
    ArtifactIntegrityError,
    ArtifactLoad,
    ArtifactState,
    ArtifactStateError,
    ManifestError,
    ReleaseManifest,
)

ARTIFACT = b"synthetic release fixture\x00\x01"
LAYER_IDS = ("model.layers.0.proj", "model.layers.1.proj")


def _manifest_fields() -> dict[str, object]:
    return {
        "schema_version": 1,
        "hash_format_version": 1,
        "layer_ids": list(LAYER_IDS),
        "artifact_size": len(ARTIFACT),
        "artifact_sha256": hashlib.sha256(ARTIFACT).hexdigest(),
    }


def _canonical_json(fields: dict[str, object]) -> bytes:
    return json.dumps(fields, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode(
        "ascii"
    )


@pytest.fixture
def test_key():
    return ed25519.Ed25519PrivateKey.generate()


def _load(
    test_key,
    *,
    artifact: bytes = ARTIFACT,
    manifest_bytes: bytes | None = None,
    signature: bytes | None = None,
) -> ArtifactLoad:
    if manifest_bytes is None:
        manifest_bytes = _canonical_json(_manifest_fields())
    if signature is None:
        signature = test_key.sign(manifest_bytes)
    return ArtifactLoad(artifact, manifest_bytes, signature)


def _verify(load: ArtifactLoad, test_key) -> ReleaseManifest:
    return load.verify(test_key.public_key().public_bytes_raw(), LAYER_IDS)


def test_manifest_matches_independent_v1_fixture() -> None:
    manifest = ReleaseManifest.from_artifact(ARTIFACT, LAYER_IDS)
    assert manifest.to_bytes() == _canonical_json(_manifest_fields())


def test_success_advances_loaded_verified_bound_ready(test_key) -> None:
    load = _load(test_key)
    assert load.state is ArtifactState.LOADED

    manifest = _verify(load, test_key)
    assert manifest.to_bytes() == _canonical_json(_manifest_fields())
    assert load.state is ArtifactState.VERIFIED
    calls: list[tuple[bytes, ReleaseManifest]] = []

    def bind(artifact: bytes, metadata: ReleaseManifest) -> tuple[int, bytes]:
        calls.append((artifact, metadata))
        return len(artifact), artifact

    load.bind(bind)
    assert load.state is ArtifactState.BOUND
    ready = load.mark_ready()
    assert load.state is ArtifactState.READY
    assert calls == [(ARTIFACT, manifest)]
    assert ready.payload == (len(ARTIFACT), ARTIFACT)
    assert ready.manifest == manifest
    with pytest.raises(FrozenInstanceError):
        ready.payload = None
    with pytest.raises(ArtifactStateError):
        load.mark_ready()
    assert load.state is ArtifactState.READY


def test_cannot_bind_or_publish_before_validation(test_key) -> None:
    load = _load(test_key)

    def unexpected_bind(*args):
        pytest.fail("unverified artifact reached binder")

    with pytest.raises(ArtifactStateError):
        load.bind(unexpected_bind)
    with pytest.raises(ArtifactStateError):
        load.mark_ready()
    assert load.state is ArtifactState.LOADED

    _verify(load, test_key)
    with pytest.raises(ArtifactStateError):
        load.mark_ready()
    assert load.state is ArtifactState.VERIFIED
    load.bind(lambda artifact, manifest: artifact)
    assert load.mark_ready().payload == ARTIFACT


@pytest.mark.parametrize(
    "manifest_bytes",
    [b"", b"{", b"[]", b"{}", b"\xff"],
    ids=["empty", "broken-json", "array", "missing-fields", "invalid-ascii"],
)
def test_malformed_manifests_fail_without_readiness(test_key, manifest_bytes: bytes) -> None:
    load = _load(test_key, manifest_bytes=manifest_bytes)
    with pytest.raises(ManifestError):
        _verify(load, test_key)
    assert load.state is ArtifactState.FAILED
    with pytest.raises(ArtifactStateError):
        load.mark_ready()


@pytest.mark.parametrize(
    "manifest_bytes",
    [
        _canonical_json(_manifest_fields())[:-1] + b',"schema_version":1}',
        json.dumps(_manifest_fields(), sort_keys=True, indent=2).encode("ascii"),
    ],
    ids=["duplicate-field-in-complete-manifest", "noncanonical-json"],
)
def test_manifest_requires_canonical_unambiguous_json(test_key, manifest_bytes: bytes) -> None:
    load = _load(test_key, manifest_bytes=manifest_bytes)
    with pytest.raises(ManifestError):
        _verify(load, test_key)
    assert load.state is ArtifactState.FAILED


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", 2),
        ("schema_version", True),
        ("hash_format_version", 2),
        ("hash_format_version", "1"),
        ("layer_ids", []),
        ("layer_ids", [LAYER_IDS[0], LAYER_IDS[0]]),
        ("artifact_size", -1),
        ("artifact_sha256", "incomplete"),
        ("unexpected_field", "content"),
    ],
    ids=[
        "schema-version", "schema-type", "hash-format-version", "hash-format-type",
        "empty-layer-list", "duplicate-layer-id", "negative-artifact-size",
        "invalid-digest-field", "unknown-field",
    ],
)
def test_manifest_fields_must_match_schema(test_key, field: str, value: object) -> None:
    fields = _manifest_fields()
    fields[field] = value
    load = _load(test_key, manifest_bytes=_canonical_json(fields))
    with pytest.raises(ManifestError):
        _verify(load, test_key)
    assert load.state is ArtifactState.FAILED


def test_layer_ids_must_match_expected_model_order(test_key) -> None:
    fields = _manifest_fields()
    fields["layer_ids"] = list(reversed(LAYER_IDS))
    load = _load(test_key, manifest_bytes=_canonical_json(fields))
    with pytest.raises(ArtifactIntegrityError):
        _verify(load, test_key)
    assert load.state is ArtifactState.FAILED


@pytest.mark.parametrize(
    "artifact",
    [ARTIFACT[:-1], ARTIFACT[:-1] + b"\x02"],
    ids=["truncated", "damaged-same-length"],
)
def test_artifact_mismatch_is_terminal_for_candidate(test_key, artifact: bytes) -> None:
    load = _load(test_key, artifact=artifact)
    with pytest.raises(ArtifactIntegrityError):
        _verify(load, test_key)
    assert load.state is ArtifactState.FAILED

    with pytest.raises(ArtifactStateError):
        _verify(load, test_key)
    with pytest.raises(ArtifactStateError):
        load.bind(lambda *_: pytest.fail("failed artifact reached binder"))
    with pytest.raises(ArtifactStateError):
        load.mark_ready()
    assert load.state is ArtifactState.FAILED

    replacement = _load(test_key)
    _verify(replacement, test_key)
    replacement.bind(lambda raw, manifest: raw)
    assert replacement.mark_ready().payload == ARTIFACT


def test_manifest_signature_requires_configured_trust_key(test_key) -> None:
    load = _load(test_key)
    other_public_key = ed25519.Ed25519PrivateKey.generate().public_key().public_bytes_raw()
    with pytest.raises(ArtifactIntegrityError):
        load.verify(other_public_key, LAYER_IDS)
    assert load.state is ArtifactState.FAILED


def test_manifest_requires_detached_signature(test_key) -> None:
    load = _load(test_key, signature=b"")
    with pytest.raises(ArtifactIntegrityError):
        _verify(load, test_key)
    assert load.state is ArtifactState.FAILED


def test_oversize_manifest_fails_before_readiness(test_key) -> None:
    load = _load(test_key, manifest_bytes=b" " * (MAX_MANIFEST_BYTES + 1))
    with pytest.raises(ManifestError):
        _verify(load, test_key)
    assert load.state is ArtifactState.FAILED


def test_empty_bound_payload_does_not_count_as_ready(test_key) -> None:
    load = _load(test_key)
    _verify(load, test_key)
    with pytest.raises(ArtifactStateError):
        load.bind(lambda *_: None)
    assert load.state is ArtifactState.FAILED
    with pytest.raises(ArtifactStateError):
        load.mark_ready()


def test_binder_error_is_not_swallowed_and_fails_candidate(test_key) -> None:
    load = _load(test_key)
    _verify(load, test_key)
    expected_error = RuntimeError("fixture bind failed")

    def fail_binding(artifact: bytes, manifest: ReleaseManifest) -> None:
        raise expected_error

    with pytest.raises(RuntimeError) as raised:
        load.bind(fail_binding)
    assert raised.value is expected_error
    assert load.state is ArtifactState.FAILED
    with pytest.raises(ArtifactStateError):
        load.mark_ready()
