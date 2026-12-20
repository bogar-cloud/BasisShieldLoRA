"""Functional tests for the explicit native host-side token counter."""

from enum import IntEnum
from importlib import import_module

import pytest

try:
    _core = import_module("shieldtorch._core")
except ModuleNotFoundError as exc:
    if exc.name != "shieldtorch._core":
        raise
    pytest.skip("optional shieldtorch._core was not built", allow_module_level=True)

from shieldtorch.steps import NativeTokenStepContext, TokenStepContext


class IntSubclass(int):
    pass


class IntChoice(IntEnum):
    ONE = 1


def test_native_alias_and_legacy_arbitrary_precision() -> None:
    assert NativeTokenStepContext is _core.TokenStepContext
    assert TokenStepContext(2**64 - 1).advance(2).step == 2**64 + 1


def test_native_step_is_immutable_and_deterministic() -> None:
    first = NativeTokenStepContext()
    second = first.advance()
    last = second.advance(count=2)
    assert (first.step, second.step, last.step) == (0, 1, 3)
    assert type(last.step) is int
    assert last == first.advance(3) == NativeTokenStepContext(step=3)
    assert hash(last) == hash(first.advance(3))
    assert repr(last) == "TokenStepContext(step=3)"
    assert last != 3
    with pytest.raises(AttributeError):
        last.step = 4


def test_native_no_op_identity_and_reset() -> None:
    existing = NativeTokenStepContext(7)
    assert existing.advance(0) is existing
    zero = existing.reset()
    assert zero.step == 0
    assert zero.reset() is zero
    assert existing.step == 7


@pytest.mark.parametrize("value", [True, False, 2.0, "2", None, IntSubclass(2), IntChoice.ONE])
def test_native_rejects_non_builtin_ints(value: object) -> None:
    with pytest.raises(TypeError, match="step must be a non-negative int"):
        NativeTokenStepContext(value)
    with pytest.raises(TypeError, match="count must be a non-negative int"):
        NativeTokenStepContext().advance(value)


@pytest.mark.parametrize("value", [-1, -(2**100)])
def test_native_rejects_negative_ints(value: int) -> None:
    with pytest.raises(ValueError, match="step must be a non-negative int"):
        NativeTokenStepContext(value)
    with pytest.raises(ValueError, match="count must be a non-negative int"):
        NativeTokenStepContext().advance(value)


def test_native_uint64_boundary_is_checked_without_wrapping() -> None:
    limit = 2**64 - 1
    assert NativeTokenStepContext().advance(limit).step == limit
    last = NativeTokenStepContext(limit)
    with pytest.raises(OverflowError, match="step exceeds.*uint64"):
        NativeTokenStepContext(limit + 1)
    with pytest.raises(OverflowError, match="count exceeds.*uint64"):
        NativeTokenStepContext().advance(limit + 1)
    with pytest.raises(OverflowError, match="advancing.*uint64"):
        last.advance()
    assert last.step == limit
