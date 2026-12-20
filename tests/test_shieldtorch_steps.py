"""Functional tests for host-side, per-token generation bookkeeping."""

from dataclasses import FrozenInstanceError
from enum import IntEnum

import pytest
import torch

from shieldtorch.steps import TokenStepContext


class _StepNumber(int):
    pass


class _StepEnum(IntEnum):
    ONE = 1


def test_advance_is_immutable_and_deterministic() -> None:
    original = TokenStepContext()
    one_token = original.advance()
    batched = one_token.advance(4)

    assert original.step == 0
    assert one_token.step == 1
    assert batched.step == 5
    assert batched == original.advance(5) == TokenStepContext(5)
    assert type(batched.step) is int
    with pytest.raises(FrozenInstanceError):
        batched.step = 6


def test_zero_advance_and_reset_preserve_existing_contexts() -> None:
    original = TokenStepContext(7)
    assert original.advance(0) is original
    started_over = original.reset()
    assert started_over == TokenStepContext()
    assert started_over.reset() is started_over
    assert original.step == 7


def test_independent_sessions_can_interleave() -> None:
    base = TokenStepContext()
    left = right = base
    left = left.advance()
    right = right.advance(3)
    left = left.advance(2)
    right = right.advance()

    assert (base.step, left.step, right.step) == (0, 3, 4)
    assert left.reset().advance(2).step == 2
    assert right.step == 4


@pytest.mark.parametrize("value", [True, False, 2.0, "2", None, _StepNumber(2), _StepEnum.ONE])
def test_non_builtin_ints_are_rejected(value: object) -> None:
    with pytest.raises(TypeError, match="step must be a non-negative int"):
        TokenStepContext(value)
    with pytest.raises(TypeError, match="count must be a non-negative int"):
        TokenStepContext().advance(value)


def test_negative_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="step must be a non-negative int"):
        TokenStepContext(-1)
    with pytest.raises(ValueError, match="count must be a non-negative int"):
        TokenStepContext(2).advance(-1)


def test_large_step_stays_an_exact_python_integer() -> None:
    assert TokenStepContext(2**64 - 1).advance(2).step == 2**64 + 1


def test_advance_neither_synchronizes_cuda_nor_reads_tensor_values(monkeypatch) -> None:
    def unexpected_tensor_or_gpu_call(*args, **kwargs):
        pytest.fail("host-side token bookkeeping must not touch GPU or tensor values")

    monkeypatch.setattr(torch.cuda, "synchronize", unexpected_tensor_or_gpu_call)
    monkeypatch.setattr(torch.cuda, "_lazy_init", unexpected_tensor_or_gpu_call)
    monkeypatch.setattr(torch.Tensor, "item", unexpected_tensor_or_gpu_call)
    monkeypatch.setattr(torch.Tensor, "cpu", unexpected_tensor_or_gpu_call)
    monkeypatch.setattr(torch.Tensor, "to", unexpected_tensor_or_gpu_call)

    assert TokenStepContext().advance().advance(8).step == 9


def test_toy_cpu_generation_and_bookkeeping_replay() -> None:
    logits = torch.tensor([[0.0, 2.0, 1.0], [1.0, 0.0, 3.0], [4.0, 2.0, 1.0]])

    def generate(start_token: int, n: int) -> list[tuple[int, int]]:
        token, state = start_token, TokenStepContext()
        emitted = []
        for _ in range(n):
            token = int(logits[token].argmax().item())
            state = state.advance()
            emitted.append((state.step, token))
        return emitted

    assert generate(0, 4) == generate(0, 4) == [(1, 1), (2, 2), (3, 0), (4, 1)]
