"""Host-side bookkeeping for a generation session.

The caller advances the context after emitting a token (or a batch of
tokens). This module neither schedules generation nor inspects tensors, so
advancing a step does not synchronize with a GPU.

The original :class:`TokenStepContext` has unbounded Python integer state.
`NativeTokenStepContext` is an explicit opt-in when the extension is built;
it uses an immutable C++ `uint64_t` and raises `OverflowError` on overflow.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from secrets import token_bytes

__all__ = ["TokenStepContext"]


def _validate_nonnegative_int(value: int, name: str) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be a non-negative int")
    if value < 0:
        raise ValueError(f"{name} must be a non-negative int")


@dataclass(frozen=True, slots=True)
class TokenStepContext:
    """Immutable generation step, starting at zero.

    The step counts tokens already emitted in this session. Keep the return
    value of :meth:`advance` as the next context. Start each independent
    session with a fresh context. The nonce identifies the session; it is
    not a secret and does not provide replay protection on its own.
    """

    step: int = 0
    nonce: bytes = field(default_factory=lambda: token_bytes(32), compare=False, repr=False, kw_only=True)

    def __post_init__(self) -> None:
        _validate_nonnegative_int(self.step, "step")
        if type(self.nonce) is not bytes or len(self.nonce) != 32:
            raise ValueError("nonce must be exactly 32 bytes")

    def advance(self, count: int = 1) -> TokenStepContext:
        """Return the state after emitting `count` additional tokens."""
        _validate_nonnegative_int(count, "count")
        if count == 0:
            return self
        return TokenStepContext(self.step + count, nonce=self.nonce)

    def reset(self) -> TokenStepContext:
        """Rewind this session. Use `new_session()` to mint a fresh nonce."""
        return self if self.step == 0 else TokenStepContext(nonce=self.nonce)

    @classmethod
    def new_session(cls) -> TokenStepContext:
        """Start a new session with an OS-generated nonce."""
        return cls()


def __getattr__(name: str):
    """Expose the explicit, bounded C++ counter without requiring a native build."""
    if name == "NativeTokenStepContext":
        from ._core import TokenStepContext as native_context

        return native_context
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
