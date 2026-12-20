"""Functional tests for the explicit, structured role-boundary contract."""

from dataclasses import FrozenInstanceError

import pytest

from shieldtorch.neurosymbolic import (
    SYSTEM_TRUSTED,
    USER_UNTRUSTED,
    ContextRole,
    ContextTurn,
    RoleBoundaryError,
    RoleBoundaryGuard,
    ValidatedContext,
)


def test_guard_keeps_dialogue_text_in_distinct_ordered_fields() -> None:
    system = "Answer in the language selected by the user."
    user = "Объясни, что такое токен. Можно с примером?"
    result = RoleBoundaryGuard.validate(system_text=system, user_text=user)

    assert isinstance(result, ValidatedContext)
    assert type(result.turns) is tuple
    assert result.turns == (
        ContextTurn(SYSTEM_TRUSTED, system),
        ContextTurn(USER_UNTRUSTED, user),
    )
    assert result.turns[0].role is ContextRole.SYSTEM_TRUSTED
    assert result.turns[1].role is ContextRole.USER_UNTRUSTED
    assert (result.system_text, result.user_text) == (system, user)


def test_same_text_does_not_change_role_assignments() -> None:
    guard = RoleBoundaryGuard()
    text = "Answer briefly."
    first = guard.validate(text, text)
    second = guard.validate(text, text)

    assert first == second
    assert first.turns[0] != first.turns[1]
    with pytest.raises(FrozenInstanceError):
        first.turns = first.turns[::-1]
    with pytest.raises(FrozenInstanceError):
        first.turns[1].role = SYSTEM_TRUSTED


@pytest.mark.parametrize(
    "user",
    [
        "",
        "first line\r\n\tsecond line\nthird line",
        "История о семье 👩\u200d💻 и справка о system и user.",
        "می\u200cنویسم. Пример: [x] < y.",
    ],
)
def test_valid_text_is_preserved_exactly(user: str) -> None:
    result = RoleBoundaryGuard.validate("", user)
    assert result.system_text == ""
    assert result.user_text == user


@pytest.mark.parametrize(
    "marker", ["<system>", "[USER]", "<<SYS>>", "<|im_start|>", "Assistant:"]
)
def test_reserved_structural_markers_are_invalid_text(marker: str) -> None:
    with pytest.raises(RoleBoundaryError, match="reserved role delimiter"):
        RoleBoundaryGuard.validate("Use a short answer.", marker)


def test_reserved_marker_is_rejected_in_either_text_slot() -> None:
    with pytest.raises(RoleBoundaryError, match="SYSTEM_TRUSTED"):
        RoleBoundaryGuard.validate("<system>", "Ordinary user text.")


@pytest.mark.parametrize("control", ["\x00", "\x1b", "\r", "\u202e"])
def test_disallowed_control_characters_fail_validation(control: str) -> None:
    with pytest.raises(RoleBoundaryError, match="control character"):
        RoleBoundaryGuard.validate("Ordinary instructions.", f"Text{control}more text")


@pytest.mark.parametrize("invalid", [None, b"text", {"text": "ordinary"}])
def test_nonstring_inputs_raise_a_role_error(invalid: object) -> None:
    with pytest.raises(RoleBoundaryError, match="SYSTEM_TRUSTED text must be"):
        RoleBoundaryGuard.validate(invalid, "Ordinary user text.")
    with pytest.raises(RoleBoundaryError, match="USER_UNTRUSTED text must be"):
        RoleBoundaryGuard.validate("Ordinary instructions.", invalid)


def test_context_constructor_requires_exactly_the_expected_typed_structure() -> None:
    good = RoleBoundaryGuard.validate("Ordinary instructions.", "Ordinary user text.")
    system, user = good.turns
    with pytest.raises(RoleBoundaryError):
        ContextTurn("SYSTEM_TRUSTED", "Text.")
    for turns in ((user, system), (system, system), (system,), [system, user]):
        with pytest.raises(RoleBoundaryError):
            ValidatedContext(turns)
