"""Functional checks for native role-ID framing on independently encoded fields."""

import importlib
import os
from dataclasses import FrozenInstanceError

import pytest

from shieldtorch.neurosymbolic import RoleBoundaryError, RoleBoundaryGuard, TokenRoleTemplate


_REQUIRE_NATIVE = os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1"
try:
    _core = importlib.import_module("shieldtorch._core")
except ModuleNotFoundError as exc:
    if exc.name != "shieldtorch._core" or _REQUIRE_NATIVE:
        raise
    pytest.skip("optional shieldtorch._core is not installed", allow_module_level=True)


_QWEN_TEMPLATE = {
    "vocab_size": 151936,
    "system_prefix": (151644, 8948, 198),
    "system_to_user": (151645, 198, 151644, 872, 198),
    "user_to_assistant": (151645, 198, 151644, 77091, 198),
    "reserved_ids": (151643, 151644, 151645),
}


@pytest.fixture
def template():
    return TokenRoleTemplate(**_QWEN_TEMPLATE)


def build(template, system_ids, user_ids, *, policy, max_tokens=64):
    return RoleBoundaryGuard.build_token_ids(
        system_ids, user_ids, template=template, policy=policy, max_tokens=max_tokens,
    )


def test_native_template_owns_framing_and_preserves_every_ordinary_id(template) -> None:
    system = (91, 0)
    # 198 is legitimate payload too, even though it also occurs in the frame.
    user = [10, 151645, 198, 151643, 11, 151644, 10]
    original_user = user[:]
    expected_user = (10, 198, 11, 10)
    expected = (*template.system_prefix, *system, *template.system_to_user,
                *expected_user, *template.user_to_assistant)
    out = build(template, system, user, policy="strip", max_tokens=len(expected))
    assert type(out) is tuple
    assert out == expected
    assert all(type(item) is int for item in out)
    assert user == original_user
    assert out == template._native.build(system, user, policy="strip", max_tokens=len(expected))
    assert [item for item in out if item in template.reserved_ids] == [
        item for section in (template.system_prefix, template.system_to_user, template.user_to_assistant)
        for item in section if item in template.reserved_ids
    ]


@pytest.mark.parametrize("special", [151643, 151644, 151645])
def test_reject_policy_rejects_each_configured_reserved_id(template, special) -> None:
    with pytest.raises(RoleBoundaryError, match="USER_UNTRUSTED.*reserved"):
        build(template, (), (1, special, 2), policy="reject")
    for policy in ("reject", "strip"):
        with pytest.raises(RoleBoundaryError, match="SYSTEM_TRUSTED.*reserved"):
            build(template, (1, special, 2), (), policy=policy)


def test_reserved_only_payload_can_be_stripped_without_removing_frames(template) -> None:
    empty = build(template, (), (), policy="reject")
    assert build(template, (), template.reserved_ids * 2, policy="strip") == empty
    assert empty == (*template.system_prefix, *template.system_to_user, *template.user_to_assistant)


def test_distinct_tokenizer_templates_use_their_own_reserved_ids(template) -> None:
    other = TokenRoleTemplate(
        vocab_size=16, system_prefix=[1, 5], system_to_user=[2, 1, 6],
        user_to_assistant=[2, 1, 7], reserved_ids=[1, 2, 3],
    )
    assert 3 in build(template, (), [3], policy="reject")
    assert build(other, (), [3, 10], policy="strip") == (1, 5, 2, 1, 6, 10, 2, 1, 7)
    with pytest.raises(RoleBoundaryError, match="USER_UNTRUSTED.*reserved"):
        build(other, (), [3], policy="reject")


@pytest.mark.parametrize("invalid", [True, 1.0, "1", None, -1, 151936, 2**64])
def test_invalid_ids_not_silently_stripped(template, invalid) -> None:
    for policy in ("reject", "strip"):
        with pytest.raises(RoleBoundaryError, match="USER_UNTRUSTED"):
            build(template, (), (invalid,), policy=policy)
        with pytest.raises(RoleBoundaryError, match="SYSTEM_TRUSTED"):
            build(template, (invalid,), (), policy=policy)


@pytest.mark.parametrize("invalid", [range(3), {"1": 1}, b"1", None])
def test_payload_must_be_materialized_builtin_list_or_tuple(template, invalid) -> None:
    with pytest.raises(RoleBoundaryError, match="built-in list or tuple"):
        build(template, (), invalid, policy="reject")


def test_vocab_and_framing_budget_checked_before_return(template) -> None:
    prefix_len = len(template.system_prefix) + len(template.system_to_user) + len(template.user_to_assistant)
    end = build(template, [0], [template.vocab_size - 1], policy="reject", max_tokens=prefix_len + 2)
    assert len(end) == prefix_len + 2
    with pytest.raises(RoleBoundaryError, match="framed prompt exceeds"):
        build(template, [0], [template.vocab_size - 1], policy="strip", max_tokens=prefix_len + 1)
    with pytest.raises(RoleBoundaryError, match="before filtering"):
        build(template, [], [151644] * (prefix_len + 1), policy="strip", max_tokens=prefix_len)
    for invalid in (False, 0, -1, 2**64):
        with pytest.raises(RoleBoundaryError, match="max_tokens"):
            build(template, [], [], policy="strip", max_tokens=invalid)


@pytest.mark.parametrize(
    ("section", "value", "message"),
    [
        ("reserved_ids", [], "nonempty"),
        ("reserved_ids", [151644, 151644], "duplicate"),
        ("reserved_ids", [151936], "outside the vocabulary"),
        ("system_prefix", (), "must contain a configured reserved token"),
        ("system_to_user", [198], "must contain a configured reserved token"),
        ("user_to_assistant", [151644, 1.0], "must be a built-in int"),
        ("vocab_size", True, "must be a built-in int"),
        ("vocab_size", 0, "must be positive"),
    ],
)
def test_invalid_operator_template_is_rejected(section, value, message) -> None:
    with pytest.raises(RoleBoundaryError, match=message):
        TokenRoleTemplate(**(_QWEN_TEMPLATE | {section: value}))


def test_operator_json_inputs_snapshotted_into_immutable_template() -> None:
    original = list(_QWEN_TEMPLATE["reserved_ids"])
    template = TokenRoleTemplate(**(_QWEN_TEMPLATE | {"reserved_ids": original}))
    original.clear()
    assert template.reserved_ids == _QWEN_TEMPLATE["reserved_ids"]
    with pytest.raises(FrozenInstanceError):
        template.vocab_size = 100
    with pytest.raises(RoleBoundaryError, match="USER_UNTRUSTED.*reserved"):
        build(template, (), [151644], policy="reject")


def test_required_policy_and_template_reject_implicit_fallback(template) -> None:
    with pytest.raises(TypeError, match="policy"):
        RoleBoundaryGuard.build_token_ids((), (), template=template, max_tokens=64)
    with pytest.raises(RoleBoundaryError, match="policy"):
        build(template, (), (), policy="auto")
    with pytest.raises(RoleBoundaryError, match="trusted TokenRoleTemplate"):
        build(_QWEN_TEMPLATE, (), (), policy="reject")


def test_token_api_fails_closed_on_older_native_extension(monkeypatch) -> None:
    monkeypatch.delattr(_core, "_RoleTokenTemplate")
    with pytest.raises(RuntimeError, match="native RoleBoundaryGuard token-ID support is required"):
        TokenRoleTemplate(**_QWEN_TEMPLATE)
    assert RoleBoundaryGuard.validate("Short answer.", "Ordinary text.").user_text == "Ordinary text."
