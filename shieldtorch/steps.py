"""Host-side bookkeeping for a generation session.

The caller advances the context after emitting a token (or a batch of
tokens). This module neither schedules generation nor inspects tensors, so
advancing a step does not synchronize with a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass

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
    value of :meth:`advance` as the next context. Independent sessions can
    share a starting context because advancing never mutates it.
    """

    step: int = 0

    def __post_init__(self) -> None:
        _validate_nonnegative_int(self.step, "step")

    def advance(self, count: int = 1) -> TokenStepContext:
        """Return the state after emitting `count` additional tokens."""
        _validate_nonnegative_int(count, "count")
        if count == 0:
            return self
        return TokenStepContext(self.step + count)

    def reset(self) -> TokenStepContext:
        """Return a context for a new session without changing this one."""
        return self if self.step == 0 else TokenStepContext()
