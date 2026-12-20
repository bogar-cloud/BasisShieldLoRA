"""Authenticated release bytes and the v2 load/verify/bind/ready lifecycle.

A release manifest is compact canonical ASCII JSON, signed out-of-band with
Ed25519. The trusted raw Ed25519 public key and expected layer IDs come from
the deployment, not from the artifact. The binder is trusted application code
and receives the exact immutable checkpoint bytes that were verified.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from threading import RLock
from typing import Generic, TypeVar, cast

SCHEMA_VERSION = 1
HASH_FORMAT_VERSION = 1
MAX_MANIFEST_BYTES = 256 * 1024
_MAX_LAYER_IDS = 4096
_MAX_ARTIFACT_SIZE = (1 << 63) - 1
_LAYER_ID = re.compile(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*", flags=re.ASCII)
_SHA256_HEX = re.compile(r"[0-9a-f]{64}", flags=re.ASCII)
_FIELDS = frozenset(
    {"schema_version", "hash_format_version", "layer_ids", "artifact_size", "artifact_sha256"}
)
_READY_PROOF = object()
T = TypeVar("T")


class ArtifactError(ValueError):
    """Base error for release artifact validation and lifecycle."""


class ManifestError(ArtifactError):
    """The manifest or expected-layer contract is invalid."""


class ArtifactIntegrityError(ArtifactError):
    """The release signature, layer order, or checkpoint bytes do not match."""


class ArtifactStateError(ArtifactError):
    """The requested lifecycle transition is unavailable."""


class ArtifactDependencyError(ArtifactError):
    """The optional v2 signature-verification dependency is unavailable."""


class ArtifactState(Enum):
    LOADED = "loaded"
    VERIFIED = "verified"
    BOUND = "bound"
    READY = "ready"
    FAILED = "failed"


def _validated_layer_ids(values: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        raise ManifestError("layer_ids must be an ordered sequence")
    if not 0 < len(values) <= _MAX_LAYER_IDS:
        raise ManifestError("layer_ids must be nonempty and within the supported count")
    ids = tuple(values)
    for value in ids:
        if type(value) is not str or len(value) > 256 or _LAYER_ID.fullmatch(value) is None:
            raise ManifestError("layer_ids must contain nonempty ASCII dotted identifiers")
    if len(set(ids)) != len(ids):
        raise ManifestError("layer_ids must be unique")
    return ids


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ManifestError("duplicate manifest field")
        result[key] = value
    return result


def _reject_json_constant(_: str) -> object:
    raise ManifestError("nonfinite JSON value in manifest")


@dataclass(frozen=True, slots=True)
class ReleaseManifest:
    """Immutable versioned schema. Parsing alone does not authenticate a manifest."""

    layer_ids: tuple[str, ...]
    artifact_size: int
    artifact_sha256: str
    schema_version: int = SCHEMA_VERSION
    hash_format_version: int = HASH_FORMAT_VERSION

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != SCHEMA_VERSION:
            raise ManifestError("unsupported schema_version")
        if type(self.hash_format_version) is not int or self.hash_format_version != HASH_FORMAT_VERSION:
            raise ManifestError("unsupported hash_format_version")
        object.__setattr__(self, "layer_ids", _validated_layer_ids(self.layer_ids))
        if type(self.artifact_size) is not int or not 1 <= self.artifact_size <= _MAX_ARTIFACT_SIZE:
            raise ManifestError("artifact_size must be a positive supported integer")
        if type(self.artifact_sha256) is not str or _SHA256_HEX.fullmatch(self.artifact_sha256) is None:
            raise ManifestError("artifact_sha256 must be 64 lowercase hexadecimal characters")

    @classmethod
    def from_artifact(cls, artifact: bytes, layer_ids: Sequence[str]) -> ReleaseManifest:
        """Create a manifest for external signing; does not create a trusted release."""
        if type(artifact) is not bytes:
            raise ManifestError("checkpoint must be immutable bytes")
        return cls(_validated_layer_ids(layer_ids), len(artifact), hashlib.sha256(artifact).hexdigest())

    @classmethod
    def from_bytes(cls, manifest_bytes: bytes) -> ReleaseManifest:
        """Parse exact canonical bytes, including their declared versions."""
        if type(manifest_bytes) is not bytes or not 0 < len(manifest_bytes) <= MAX_MANIFEST_BYTES:
            raise ManifestError("manifest must be nonempty bytes within the size limit")
        try:
            data = json.loads(
                manifest_bytes.decode("ascii"),
                object_pairs_hook=_unique_pairs,
                parse_constant=_reject_json_constant,
            )
        except ManifestError:
            raise
        except (UnicodeError, ValueError, RecursionError) as exc:
            raise ManifestError("invalid manifest JSON") from exc
        if type(data) is not dict or set(data) != _FIELDS:
            raise ManifestError("manifest fields do not match the supported schema")
        if type(data["layer_ids"]) is not list:
            raise ManifestError("layer_ids must be a JSON array")
        manifest = cls(
            layer_ids=_validated_layer_ids(data["layer_ids"]),
            artifact_size=data["artifact_size"],
            artifact_sha256=data["artifact_sha256"],
            schema_version=data["schema_version"],
            hash_format_version=data["hash_format_version"],
        )
        if manifest.to_bytes() != manifest_bytes:
            raise ManifestError("manifest bytes are not canonical")
        return manifest

    def to_bytes(self) -> bytes:
        """Canonical ASCII bytes to sign or verify, with no trailing newline."""
        result = json.dumps(
            {
                "schema_version": self.schema_version,
                "hash_format_version": self.hash_format_version,
                "layer_ids": self.layer_ids,
                "artifact_size": self.artifact_size,
                "artifact_sha256": self.artifact_sha256,
            },
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("ascii")
        if len(result) > MAX_MANIFEST_BYTES:
            raise ManifestError("manifest exceeds the size limit")
        return result


def _verify_signature(public_key: bytes, signature: bytes, manifest_bytes: bytes) -> None:
    if type(public_key) is not bytes or len(public_key) != 32:
        raise ArtifactIntegrityError("trusted Ed25519 public key must be 32 raw bytes")
    if type(signature) is not bytes or len(signature) != 64:
        raise ArtifactIntegrityError("Ed25519 signature must be 64 raw bytes")
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError as exc:
        raise ArtifactDependencyError("install the v2 extra for release signature verification") from exc

    try:
        Ed25519PublicKey.from_public_bytes(public_key).verify(signature, manifest_bytes)
    except (InvalidSignature, ValueError) as exc:
        raise ArtifactIntegrityError("release manifest signature did not verify") from exc


@dataclass(frozen=True, slots=True, init=False)
class ReadyRelease(Generic[T]):
    """Publication handle issued only after successful verification and binding.

    The payload itself is application-owned; never mutate it while it is being
    served. The readiness wrapper and its manifest are immutable.
    """

    payload: T
    manifest: ReleaseManifest

    def __init__(self, payload: T, manifest: ReleaseManifest, *, _proof: object) -> None:
        if _proof is not _READY_PROOF:
            raise ArtifactStateError("ready handles must be issued by the artifact lifecycle")
        object.__setattr__(self, "payload", payload)
        object.__setattr__(self, "manifest", manifest)


class ArtifactLoad(Generic[T]):
    """One release candidate; failure is terminal and never invokes a fallback."""

    __slots__ = (
        "_artifact", "_manifest_bytes", "_signature", "_state", "_lock",
        "_busy", "_manifest", "_payload",
    )

    def __init__(self, artifact: bytes, manifest_bytes: bytes, signature: bytes) -> None:
        if any(type(value) is not bytes for value in (artifact, manifest_bytes, signature)):
            raise ManifestError("checkpoint, manifest and signature must be immutable bytes")
        self._artifact: bytes | None = artifact
        self._manifest_bytes = manifest_bytes
        self._signature = signature
        self._state = ArtifactState.LOADED
        self._lock = RLock()
        self._busy = False
        self._manifest: ReleaseManifest | None = None
        self._payload: T | None = None

    @property
    def state(self) -> ArtifactState:
        with self._lock:
            return self._state

    def _begin(self, expected: ArtifactState) -> None:
        if self._busy or self._state is not expected:
            raise ArtifactStateError(f"cannot transition from {self._state.value}; expected {expected.value}")
        self._busy = True

    def _fail(self) -> None:
        with self._lock:
            self._state = ArtifactState.FAILED
            self._busy = False
            self._artifact = None
            self._manifest = None
            self._payload = None

    def verify(self, public_key: bytes, expected_layer_ids: Sequence[str]) -> ReleaseManifest:
        """Check the signature, exact layer order, and immutable checkpoint bytes."""
        with self._lock:
            self._begin(ArtifactState.LOADED)
            artifact = cast(bytes, self._artifact)
        try:
            if not 0 < len(self._manifest_bytes) <= MAX_MANIFEST_BYTES:
                raise ManifestError("manifest must be nonempty bytes within the size limit")
            _verify_signature(public_key, self._signature, self._manifest_bytes)
            manifest = ReleaseManifest.from_bytes(self._manifest_bytes)
            if manifest.layer_ids != _validated_layer_ids(expected_layer_ids):
                raise ArtifactIntegrityError("manifest layer order differs from the deployment")
            if manifest.artifact_size != len(artifact):
                raise ArtifactIntegrityError("checkpoint size differs from the manifest")
            if not hmac.compare_digest(manifest.artifact_sha256, hashlib.sha256(artifact).hexdigest()):
                raise ArtifactIntegrityError("checkpoint SHA-256 differs from the manifest")
        except BaseException:
            self._fail()
            raise
        with self._lock:
            self._manifest = manifest
            self._state = ArtifactState.VERIFIED
            self._busy = False
        return manifest

    def bind(self, binder: Callable[[bytes, ReleaseManifest], T]) -> None:
        """Call a trusted binder on the verified byte snapshot, not a mutable path."""
        with self._lock:
            self._begin(ArtifactState.VERIFIED)
            artifact = cast(bytes, self._artifact)
            manifest = cast(ReleaseManifest, self._manifest)
        try:
            payload = binder(artifact, manifest)
            if payload is None:
                raise ArtifactStateError("binder did not return a release payload")
        except BaseException:
            self._fail()
            raise
        with self._lock:
            self._payload = payload
            self._artifact = None
            self._state = ArtifactState.BOUND
            self._busy = False

    def mark_ready(self) -> ReadyRelease[T]:
        """Issue the immutable handle consumed by the serving snapshot manager."""
        with self._lock:
            if self._busy or self._state is not ArtifactState.BOUND:
                raise ArtifactStateError(f"cannot issue readiness from {self._state.value}")
            ready = ReadyRelease(
                cast(T, self._payload), cast(ReleaseManifest, self._manifest), _proof=_READY_PROOF,
            )
            self._state = ArtifactState.READY
            return ready
