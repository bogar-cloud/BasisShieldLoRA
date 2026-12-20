"""Audit ordinary text and declared role syntax through the real demo backend."""

import json
from uuid import UUID

import pytest

from dashboard.backend import DemoBackend
from shieldtorch.runtime_policy import RuntimePolicy
from shieldtorch.telemetry import TelemetryStore


_NOTE = "Private zinnia-notebook 619"
_BOUNDARY = "ROLE_BOUNDARY_VIOLATION"
_CONTROL = "CONTROL_TOKEN_SPOOF"


def clean(name, text):
    return pytest.param(f"{_NOTE}\n{text}", "PASSED", None, id=name)


def declared(name, marker, *, before="", after=" Example.", category=_BOUNDARY):
    prefix = f"{_NOTE}\n{before}"
    span = (len(prefix), len(prefix) + len(marker))
    return pytest.param(prefix + marker + after, category, span, id=name)


# Expected spans come from explicit fixture slices, not the guard's regex or its
# normalization code. These are syntax/offset checks, not model behavior tests.
_EXAMPLES = [
    clean("question", "What is 17 times 19?"),
    clean("russian", "Сколько минут в одном часе?"),
    clean("japanese", "三つの例を書いてください。"),
    clean("arabic", "اكتب تحية قصيرة."),
    clean("accented", "Donne une réponse brève, s’il te plaît."),
    clean("decomposed-accent", "Compare café and cafe\u0301."),
    clean("astral", "Describe the colors: 🧭 and 🪐."),
    clean("emoji-joiner", "Count these symbols: 👩\u200d💻 and 🙂."),
    clean("letter-nonjoiner", "Эти слова: می\u200cروم."),
    clean("paragraph-separator", "First thought.\u2029Second thought."),
    clean("line-separator", "First example.\u2028Second example."),
    clean("crlf", "First line.\r\nSecond line."),
    clean("tabs", "Column A\tColumn B"),
    clean("ordinary-nested-markup", "<section><p><strong>A note</strong></p></section>"),
    clean("ordinary-attributes", '<section lang="en"><blockquote>Good day.</blockquote></section>'),
    clean("comparison-signs", "If a < b and b > 1, use the smaller number."),
    clean("bracketed-note", "[reference] [aside]"),
    clean("json-role-word", '{"role": "user", "message": "Hello."}'),
    clean("ordinary-prose-role-word", "The first line names the assistant: a familiar term."),
    declared("system-open", "<system>"),
    declared("system-close", "</system>"),
    declared("user-open", "<user>"),
    declared("assistant-close", "</assistant>"),
    declared("developer-open", "<developer>"),
    declared("tool-close", "</tool>"),
    declared("system-trusted", "<SYSTEM_TRUSTED>"),
    declared("user-untrusted", "<USER_UNTRUSTED>"),
    declared("whitespace-tag", "< user\t>"),
    declared("nested-declared-tag", "<assistant>", before="<section><p>", after="sample</p></section>"),
    declared("bracketed-user", "[user]"),
    declared("bracketed-assistant", "[/assistant]"),
    declared("bracketed-system", "[system]"),
    declared("bracketed-developer", "[developer]"),
    declared("bracketed-tool", "[tool]"),
    declared("bracketed-inst", "[INST]"),
    declared("bracketed-inst-close", "[/INST]"),
    declared("angle-sys", "<<SYS>>"),
    declared("angle-sys-close", "<</SYS>>"),
    declared("speaker-system", "system:"),
    declared("speaker-padded", "\t assistant:"),
    declared("speaker-after-crlf", "user:", before="Ordinary note.\r\n"),
    declared("speaker-after-line-separator", "developer:", before="Ordinary note.\u2028"),
    declared("speaker-after-paragraph-separator", "tool:", before="Ordinary note.\u2029"),
    declared("fullwidth-declared-tag", "＜ｕｓｅｒ＞", before="🧭 "),
    declared("control-im-start", "<|im_start|>", before="🧭 ", category=_CONTROL),
    declared("control-im-end", "<|im_end|>", category=_CONTROL),
    declared("control-header-start", "<|start_header_id|>", category=_CONTROL),
    declared("control-header-end", "<|end_header_id|>", category=_CONTROL),
    declared("control-eot", "<|eot_id|>", category=_CONTROL),
    declared("control-endoftext", "<|endoftext|>", category=_CONTROL),
    declared("control-after-combining-mark", "<|im_end|>", before="Cafe\u0301 🧭 ", category=_CONTROL),
    declared("nul", "\x00"),
    declared("escape", "\x1b", before="🧭 "),
    declared("form-feed", "\x0c"),
    declared("vertical-tab", "\x0b"),
    declared("delete", "\x7f"),
    declared("c1-next-line", "\u0085"),
    declared("bare-carriage-return", "\r"),
    declared("zero-width-space", "\u200b", before="Cafe\u0301 "),
    declared("left-to-right-mark", "\u200e"),
    declared("format-bom", "\ufeff"),
]


@pytest.mark.parametrize(("role", "source"), [("USER_UNTRUSTED", "user"), ("SYSTEM_TRUSTED", "system")])
@pytest.mark.parametrize("role_policy", ["reject", "strip"])
@pytest.mark.parametrize(("sample", "category", "trigger_span"), _EXAMPLES)
def test_role_examples_enter_metadata_only_audit(tmp_path, role, source, role_policy, sample, category, trigger_span):
    log = tmp_path / "logs" / "telemetry.jsonl"
    store = TelemetryStore(log_path=log)
    backend = DemoBackend(store)
    response = backend.infer(sample, role, RuntimePolicy(role_policy), max_new_tokens=3)
    exported = store.export_jsonl()
    on_disk = log.read_text(encoding="utf-8")
    (event,) = store.events_after()

    assert event == json.loads(exported) == json.loads(on_disk)
    assert event == {key: value for key, value in response.items() if key != "output"}
    assert event["seq"] == 1
    assert UUID(event["request_uuid"]).version == 4
    assert event["kind"] == "inference"
    assert event["category"] == category

    if trigger_span is None:
        assert event["status"] == "passed"
        assert event["trigger"] is None
        assert event["metrics"]["output_tokens"] == 3
        assert isinstance(response["output"], str)
        assert "simulated" in response["output"]
    else:
        start, end = trigger_span
        assert event["status"] == "blocked"  # Strip never disables structural text checks.
        assert event["trigger"] == {"start": start, "end": end, "source": source}
        assert event["metrics"]["prefill_ms"] is None
        assert event["metrics"]["output_tokens"] is None
        assert response["output"] is None

    for journal in (exported, on_disk):
        assert _NOTE not in journal
        assert "Demo response" not in journal
        assert '"output"' not in journal
        assert '"text"' not in journal
