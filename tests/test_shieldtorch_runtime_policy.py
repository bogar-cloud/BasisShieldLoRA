"""Role diagnostics and safe runtime policy snapshots, independent of the UI."""

import sys
from dataclasses import FrozenInstanceError
from threading import Barrier, Thread

import pytest

from shieldtorch.neurosymbolic import RoleBoundaryGuard, TokenRoleTemplate
from shieldtorch.runtime_policy import (
    RoleContextBudgetError,
    RoleGuardViolation,
    RoleTokenAssemblyError,
    RuntimePolicy,
    RuntimePolicyStore,
    assemble_role_token_ids,
    guard_role_text,
    guard_role_token_ids,
)


def test_policy_is_immutable_and_update_is_all_or_nothing():
    store = RuntimePolicyStore()
    first = store.snapshot()
    assert first.to_dict() == {"role_policy": "reject", "alarm": False}
    with pytest.raises(FrozenInstanceError):
        first.alarm = True
    second = store.update(role_policy="strip", alarm=True)
    assert first is not second
    assert first.to_dict() == {"role_policy": "reject", "alarm": False}
    assert second.to_dict() == {"role_policy": "strip", "alarm": True}
    with pytest.raises(ValueError):
        store.update(role_policy="off", alarm=False)
    assert store.snapshot() is second
    second.to_dict()["alarm"] = False
    assert store.snapshot().alarm is True


@pytest.mark.parametrize(
    "change",
    [
        {"role_policy": None},
        {"role_policy": True},
        {"role_policy": "disabled"},
        {"role_policy": "REJECT"},
        {"alarm": 1},
        {"alarm": "true"},
        {"alarm": []},
        {"integrity": False},
        {"skip_guard": True},
    ],
)
def test_policy_only_accepts_explicit_modes_and_a_boolean(change):
    store = RuntimePolicyStore()
    with pytest.raises(ValueError):
        store.update(**change)
    assert store.snapshot() == RuntimePolicy()


def test_simultaneous_updates_of_separate_policy_fields_do_not_overwrite_each_other():
    store = RuntimePolicyStore()
    start = Barrier(3, timeout=5)

    def update(**patch):
        start.wait()
        store.update(**patch)

    first = Thread(target=update, kwargs={"role_policy": "strip"})
    second = Thread(target=update, kwargs={"alarm": True})
    first.start()
    second.start()
    start.wait()
    first.join(5)
    second.join(5)
    assert not first.is_alive() and not second.is_alive()
    assert store.snapshot() == RuntimePolicy(role_policy="strip", alarm=True)


@pytest.mark.parametrize(
    "system,user,source,match,category",
    [
        ("system text", "plain [assistant] label", "user", "[assistant]", "ROLE_BOUNDARY_VIOLATION"),
        ("a <system> label", "<user>", "system", "<system>", "ROLE_BOUNDARY_VIOLATION"),
        ("system text", "🚀 <|start_header_id|>", "user", "<|start_header_id|>", "CONTROL_TOKEN_SPOOF"),
        ("system text", "👩‍💻 ＜ｕｓｅｒ＞", "user", "＜ｕｓｅｒ＞", "ROLE_BOUNDARY_VIOLATION"),
        ("system text", "e\u0301 ＜ｕｓｅｒ＞", "user", "＜ｕｓｅｒ＞", "ROLE_BOUNDARY_VIOLATION"),
        ("system text", "가 <|im_start|>", "user", "<|im_start|>", "CONTROL_TOKEN_SPOOF"),
        ("system text", "🐱\u2028  system:", "user", "  system:", "ROLE_BOUNDARY_VIOLATION"),
        ("system text", "plain\r\n\t user:", "user", "\t user:", "ROLE_BOUNDARY_VIOLATION"),
        ("system text", "🧪text\0tail", "user", "\0", "ROLE_BOUNDARY_VIOLATION"),
        ("system text", "plain\ud800text", "user", "\ud800", "ROLE_BOUNDARY_VIOLATION"),
    ],
)
def test_confirmed_violations_report_only_exact_original_code_points(system, user, source, match, category):
    text = system if source == "system" else user
    with pytest.raises(RoleGuardViolation) as raised:
        guard_role_text(system, user)
    issue = raised.value
    start = text.index(match)
    assert issue.category == category
    assert issue.trigger == {"source": source, "start": start, "end": start + len(match)}
    assert text[issue.trigger["start"]:issue.trigger["end"]] == match
    assert text not in str(issue)
    assert issue.__cause__ is None and issue.__context__ is None


def test_clean_text_is_about_structure_not_instructions_and_is_never_rewritten():
    system = "Calculator role"
    user = "Normal text, 🎇, combining e\u0301\r\n\t, and [ordinary] newlines."
    context = guard_role_text(system, user)
    assert context == RoleBoundaryGuard.validate(system, user)
    assert context.system_text == system and context.user_text == user


def test_unattributable_guard_issue_uses_no_guess(monkeypatch):
    from shieldtorch.neurosymbolic import RoleBoundaryError

    def reject(system, user):
        raise RoleBoundaryError("implementation supplied an unknown reason")

    monkeypatch.setattr(RoleBoundaryGuard, "validate", staticmethod(reject))
    with pytest.raises(RoleGuardViolation) as raised:
        guard_role_text("private system", "user")
    assert raised.value.category == "ROLE_BOUNDARY_VIOLATION"
    assert raised.value.trigger is None
    assert "private" not in repr(raised.value)


@pytest.fixture
def template():
    pytest.importorskip("shieldtorch._core")
    return TokenRoleTemplate(
        vocab_size=15, system_prefix=[10, 1], system_to_user=[11, 10, 2],
        user_to_assistant=[11, 10, 3], reserved_ids=[10, 11, 12],
    )


def test_native_strip_preserves_ordinary_ids_and_emits_only_diagnostic_offsets(template):
    context = guard_role_text("plain", "🐱 x z")
    output, issue = assemble_role_token_ids(
        context, [4], [7, 12, 8], template=template, policy=RuntimePolicy(role_policy="strip"),
        max_tokens=20, user_offsets=[(0, 1), (2, 3), (4, 5)],
    )
    assert output == (10, 1, 4, 11, 10, 2, 7, 8, 11, 10, 3)
    assert issue.category == "CONTROL_TOKEN_SPOOF"
    assert issue.trigger == {"source": "user", "start": 2, "end": 3}
    issue.trigger["start"] = 0
    assert issue.trigger["start"] == 2


def test_native_reject_honors_occurrence_offset_while_missing_offset_remains_null(template):
    for offsets, expected in ((None, None), ([(0, 1), (2, 3)], {"source": "user", "start": 2, "end": 3})):
        with pytest.raises(RoleGuardViolation) as raised:
            guard_role_token_ids(
                "plain", "🐱 x", [4], [7, 12], template=template, policy=RuntimePolicy(),
                max_tokens=20, user_offsets=offsets,
            )
        assert raised.value.category == "CONTROL_TOKEN_SPOOF"
        assert raised.value.trigger == expected


@pytest.mark.parametrize("role_policy", ["reject", "strip"])
def test_trusted_reserved_id_or_text_failure_remains_blocked_in_all_modes(template, role_policy):
    policy = RuntimePolicy(role_policy=role_policy, alarm=False)
    with pytest.raises(RoleGuardViolation) as raised:
        guard_role_token_ids(
            "plain", "x", [12], [7], template=template, policy=policy,
            max_tokens=20, system_offsets=[(0, 3)],
        )
    assert raised.value.category == "CONTROL_TOKEN_SPOOF"
    assert raised.value.trigger == {"source": "system", "start": 0, "end": 3}
    with pytest.raises(RoleGuardViolation) as raised:
        guard_role_token_ids("plain", "<user>", [4], [7], template=template, policy=policy, max_tokens=20)
    assert raised.value.category == "ROLE_BOUNDARY_VIOLATION"


@pytest.mark.parametrize("budget", [0, -1, True, 1.0, sys.maxsize + 1])
def test_unusable_remaining_context_stops_before_native_assembly(monkeypatch, budget):
    def unexpected_native(*args, **kwargs):
        pytest.fail("unusable budget should be identified before native assembly")

    monkeypatch.setattr(RoleBoundaryGuard, "build_token_ids", staticmethod(unexpected_native))
    with pytest.raises(RoleContextBudgetError, match="available model context") as raised:
        guard_role_token_ids("private prompt", "x", [4], [7], template=None,
                             policy=RuntimePolicy(), max_tokens=budget)
    assert not isinstance(raised.value, RoleGuardViolation)
    assert "private" not in repr(raised.value)


@pytest.mark.parametrize(("ids", "budget"), [([7], 3), ([7], 9), ([7] * 11, 10)])
@pytest.mark.parametrize("role_policy", ["reject", "strip"])
def test_native_framing_and_raw_input_budget_errors_are_not_security_alarms(template, ids, budget, role_policy):
    with pytest.raises(RoleContextBudgetError, match="available model context") as raised:
        guard_role_token_ids("private prompt", "x", [4], ids, template=template,
                             policy=RuntimePolicy(role_policy=role_policy), max_tokens=budget)
    assert not isinstance(raised.value, RoleGuardViolation)
    assert "private" not in repr(raised.value)
    assert raised.value.__context__ is None


def test_prompt_that_uses_the_entire_budget_is_accepted(template):
    ids, issue = guard_role_token_ids("plain", "x", [4], [7], template=template,
                                    policy=RuntimePolicy(), max_tokens=10)
    assert len(ids) == 10 and issue is None


@pytest.mark.parametrize("ids", [[True], [100], "bad token list"])
def test_unexpected_tokenizer_output_is_an_ordinary_sanitized_error(template, ids):
    with pytest.raises(RoleTokenAssemblyError, match="could not assemble tokenized role fields") as raised:
        guard_role_token_ids("private prompt", "x", [4], ids, template=template,
                             policy=RuntimePolicy(), max_tokens=20)
    assert not isinstance(raised.value, RoleGuardViolation)
    assert "private" not in repr(raised.value) and "bad token list" not in repr(raised.value)
    assert raised.value.__context__ is None
