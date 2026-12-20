"""Fresh session IDs without entropy reads or tensor work on token advance."""

from importlib import import_module
import os
import secrets

import pytest

import shieldtorch.steps as steps


@pytest.fixture(params=["python", "native"])
def context_type(request):
    if request.param == "native":
        try:
            return import_module("shieldtorch._core").TokenStepContext
        except ModuleNotFoundError as exc:
            if exc.name != "shieldtorch._core" or os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
                raise
            pytest.skip("optional shieldtorch._core was not built")
    return steps.TokenStepContext


def test_new_session_uses_a_fresh_nonce(context_type):
    contexts = [context_type.new_session() for _ in range(128)]
    assert all(c.step == 0 and type(c.nonce) is bytes and len(c.nonce) == 32 for c in contexts)
    assert len({c.nonce for c in contexts}) == len(contexts)


def test_advance_and_rewind_keep_the_session_nonce(context_type):
    session = context_type()
    next_step = session.advance(4).advance()
    assert next_step.step == 5
    assert next_step.nonce == session.nonce == next_step.reset().nonce
    assert context_type.new_session().nonce != session.nonce
    with pytest.raises(AttributeError):
        next_step.nonce = b"invalid"


def test_entropy_is_requested_once_per_session_and_never_while_stepping(context_type, monkeypatch):
    draws = []

    def token_bytes(size):
        draws.append(size)
        return bytes([len(draws)]) * size

    monkeypatch.setattr(steps, "token_bytes", token_bytes)
    monkeypatch.setattr(secrets, "token_bytes", token_bytes)

    session = context_type.new_session()
    assert draws == [32]
    context = session
    for _ in range(64):
        context = context.advance()
    assert context.step == 64
    assert context.advance(0) is context
    assert context.reset().reset().step == 0
    assert context.nonce == context.reset().nonce == session.nonce == b"\x01" * 32
    assert draws == [32]
    assert context_type.new_session().nonce == b"\x02" * 32
    assert draws == [32, 32]


def test_entropy_failure_is_reported_at_session_start(context_type, monkeypatch):
    session = context_type()

    def unavailable(size):
        raise OSError("test entropy source unavailable")

    monkeypatch.setattr(steps, "token_bytes", unavailable)
    monkeypatch.setattr(secrets, "token_bytes", unavailable)
    assert session.advance().reset().nonce == session.nonce
    with pytest.raises(OSError, match="test entropy source unavailable"):
        context_type.new_session()


def test_nonce_does_not_change_legacy_step_comparison_hash_or_repr(context_type):
    first = context_type(step=7)
    second = context_type.new_session().advance(7)
    assert first.nonce != second.nonce
    assert first == second
    assert hash(first) == hash(second)
    assert repr(first) == repr(second) == "TokenStepContext(step=7)"
