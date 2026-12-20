"""Verify an operator-selected model bundle before initializing a service.

The manifest is either supplied by a trusted caller or authenticated with a
separately provisioned Ed25519 public key. An unhashed or unsigned manifest
found next to the files is not an authority on their authenticity.

Use an operator-controlled, read-only snapshot for the lifetime of the loaded
model. This check is not a sandbox and does not freeze files or establish
atomicity between verification and later opens by model code.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from threading import Lock
from typing import Generic, TypeVar, cast

from .manifest import MAX_MANIFEST_BYTES, BundleManifest, BundleManifestError


_T = TypeVar("_T")
_UNSET = object()


class BundleState(str, Enum):
    NEW = "new"
    VERIFIED = "verified"
    READY = "ready"
    FAILED = "failed"


class BundleStateError(RuntimeError):
    """A lifecycle transition was attempted in the wrong state."""


class BundleSignatureError(BundleManifestError):
    """The detached signature did not authenticate the manifest bytes."""


@dataclass(frozen=True, slots=True)
class VerifiedBundle:
    """Read-only handle to the verified inventory in an immutable snapshot."""

    root: Path
    manifest: BundleManifest
    _paths: frozenset[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_paths", frozenset(entry.path for entry in self.manifest.files))

    def path(self, member: str) -> Path:
        """Return the snapshot path for a member in the verified inventory."""
        if type(member) is not str:
            raise TypeError("bundle member must be a POSIX path string")
        if member not in self._paths:
            raise KeyError(f"unlisted bundle member: {member!r}")
        return self.root / member


class BundleGate(Generic[_T]):
    """One initialization attempt; failed candidates never become ready.

    Construct with a manifest delivered via a trusted channel, or use
    :meth:`from_signed` with an operator-provisioned public key. A constructed
    gate is not verified. File and initializer exceptions propagate unchanged
    and make that gate terminal; a retry requires a fresh gate.
    """

    def __init__(
        self,
        root: str | Path,
        trusted_manifest: BundleManifest,
        *,
        required_paths: Iterable[str] | None = None,
    ) -> None:
        if not isinstance(trusted_manifest, BundleManifest):
            raise TypeError("trusted_manifest must be a BundleManifest")
        if isinstance(required_paths, (str, bytes)):
            raise TypeError("required_paths must be an iterable of member paths")
        # Preserve symlink components for the manifest verifier. Do not resolve
        # them here or let later changes to cwd select a different snapshot.
        self._root = Path(root).absolute()
        self._manifest = trusted_manifest
        self._required_paths = tuple(required_paths) if required_paths is not None else None
        self._state = BundleState.NEW
        self._verified: VerifiedBundle | None = None
        self._payload: _T | object = _UNSET
        self._busy = False
        self._lock = Lock()

    @classmethod
    def from_signed(
        cls,
        root: str | Path,
        manifest_bytes: bytes,
        signature: bytes,
        public_key: bytes,
        *,
        required_paths: Iterable[str] | None = None,
    ) -> BundleGate[_T]:
        """Authenticate exact bytes using a trusted raw Ed25519 public key.

        Accept a 32-byte public key and 64-byte detached signature. Signature
        checking never uses a key supplied by the manifest or file bundle.
        This constructor authenticates the manifest only; it does not read or
        verify the listed files until `verify()` or `initialize()`.
        """
        if type(manifest_bytes) is not bytes:
            raise TypeError("manifest_bytes must be bytes")
        if not manifest_bytes or len(manifest_bytes) > MAX_MANIFEST_BYTES:
            raise BundleManifestError("manifest must be nonempty and within the size limit")
        if type(public_key) is not bytes or len(public_key) != 32:
            raise BundleSignatureError("trusted Ed25519 public key must be 32 raw bytes")
        if type(signature) is not bytes or len(signature) != 64:
            raise BundleSignatureError("detached Ed25519 signature must be 64 raw bytes")
        try:
            from cryptography.exceptions import InvalidSignature
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        except ImportError as exc:
            raise ImportError("install the [v2] extra to verify signed bundle manifests") from exc
        try:
            Ed25519PublicKey.from_public_bytes(public_key).verify(signature, manifest_bytes)
        except (InvalidSignature, ValueError) as exc:
            raise BundleSignatureError("bundle manifest signature did not verify") from exc
        return cls(root, BundleManifest.from_bytes(manifest_bytes), required_paths=required_paths)

    @property
    def state(self) -> BundleState:
        with self._lock:
            return self._state

    @property
    def ready(self) -> bool:
        return self.state is BundleState.READY

    @property
    def payload(self) -> _T:
        with self._lock:
            if self._state is not BundleState.READY:
                raise BundleStateError("bundle is not ready")
            return cast(_T, self._payload)

    def _begin(self, expected: BundleState) -> None:
        # Mutation is serialized by the caller's lock, but file IO and user
        # code run without that lock. Concurrent/reentrant transitions fail
        # immediately rather than running verification or initializing twice.
        if self._busy or self._state is not expected:
            raise BundleStateError(f"cannot transition from {self._state.value}; expected {expected.value}")
        self._busy = True

    def _fail(self) -> None:
        with self._lock:
            self._state = BundleState.FAILED
            self._verified = None
            self._payload = _UNSET
            self._busy = False

    def verify(self) -> VerifiedBundle:
        """Check all manifest members once; repeat calls reuse the handle."""
        with self._lock:
            if not self._busy and self._verified is not None:
                return self._verified
            self._begin(BundleState.NEW)
        try:
            self._manifest.verify(self._root, required_paths=self._required_paths)
            verified = VerifiedBundle(self._root, self._manifest)
        except BaseException:
            self._fail()
            raise
        with self._lock:
            self._verified = verified
            self._state = BundleState.VERIFIED
            self._busy = False
        return verified

    def initialize(self, initializer: Callable[[VerifiedBundle], _T]) -> _T:
        """Verify the snapshot, then run one initializer and publish its result."""
        if not callable(initializer):
            raise TypeError("initializer must be callable")
        verified = self.verify()
        with self._lock:
            self._begin(BundleState.VERIFIED)
        try:
            payload = initializer(verified)
        except BaseException:
            self._fail()
            raise
        with self._lock:
            self._payload = payload
            self._state = BundleState.READY
            self._busy = False
        return payload
