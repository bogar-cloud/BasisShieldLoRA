"""Request-scoped context and atomic publication of ready release snapshots."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from typing import Generic, TypeVar

from .release_artifact import ReadyRelease


_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class InferenceContext:
    """Caller-supplied position seed for one inference step.

    The request owns its position; sharing the layer does not advance this
    context or change the positions observed by another request.
    """

    token_seed: int

    def __post_init__(self) -> None:
        if type(self.token_seed) is not int:
            raise TypeError("token_seed must be an int (not bool)")
        if not 0 <= self.token_seed < (1 << 64):
            raise ValueError("token_seed must be in the unsigned 64-bit range")


@dataclass(frozen=True, slots=True)
class PreviousLayerLink:
    """Metadata captured from the previous layer when constructing a snapshot."""

    layer_id: str
    adapter_hash: bytes


class SnapshotUnavailableError(RuntimeError):
    """No verified, bound, and ready snapshot has been published."""


class SnapshotStore(Generic[_T]):
    """Publish complete snapshots; each request acquires exactly one reference.

    Build and verify each candidate on a fresh model before publication. The
    wrapper is immutable, not its payload's tensors: a published payload must
    not be adapted, rebound, or otherwise mutated by its owner or by a reader.
    A request retains its captured snapshot through its entire execution even
    if a new one is published.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._active: ReadyRelease[_T] | None = None

    def publish(self, ready: ReadyRelease[_T]) -> None:
        """Replace the active reference only with a fully ready snapshot."""
        if not isinstance(ready, ReadyRelease):
            raise TypeError("only a ReadyRelease may be published")
        with self._lock:
            self._active = ready

    def reload(self, build_ready: Callable[[], ReadyRelease[_T]]) -> ReadyRelease[_T]:
        """Build privately, then publish; failures leave the active snapshot unchanged."""
        ready = build_ready()
        self.publish(ready)
        return ready

    def capture(self) -> ReadyRelease[_T]:
        """Return the snapshot to use for this request, not just this operation."""
        with self._lock:
            active = self._active
        if active is None:
            raise SnapshotUnavailableError("no release snapshot is ready")
        return active
