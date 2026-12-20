"""Backend role, integrity, and trace behavior without any browser assumptions."""

from __future__ import annotations

import json

import pytest

from dashboard.backend import BackendConfigurationError, DemoBackend, NativeBackend, _GpuMeter
from shieldtorch.runtime_policy import RuntimePolicy
from shieldtorch.telemetry import TelemetryStore


def test_demo_keeps_text_out_of_telemetry_and_marks_unknown_integrity(tmp_path):
    log = tmp_path / "logs" / "telemetry.jsonl"
    store = TelemetryStore(log_path=log)
    backend = DemoBackend(store)
    assert backend.state()["integrity"] == "demo"
    assert backend.state()["hardware"]["source"] == "demo"
    clean = backend.infer("private phrase", "USER_UNTRUSTED", RuntimePolicy())
    assert clean["status"] == "passed" and "simulated" in clean["output"]
    blocked = backend.infer("🦉 <|demo-marker|>", "USER_UNTRUSTED", RuntimePolicy("strip"))
    assert blocked["category"] == "CONTROL_TOKEN_SPOOF" and blocked["status"] == "blocked"
    assert blocked["trigger"] == {"start": 2, "end": 17, "source": "user"}
    assert blocked["output"] is None
    blocked_system = backend.infer("system: local request", "SYSTEM_TRUSTED", RuntimePolicy())
    assert blocked_system["trigger"]["source"] == "system"
    exported = log.read_text(encoding="utf-8")
    assert all(phrase not in exported for phrase in ("private phrase", "demo-marker", "simulated", "local request"))
    assert all("output" not in event for event in store.events_after())


def test_demo_self_check_reports_no_real_manifest_or_model():
    backend = DemoBackend(TelemetryStore())
    updates = []
    check = backend.self_check(RuntimePolicy(), lambda *stage: updates.append(stage))
    assert check["status"] == "passed"
    assert [(row["name"], row["status"]) for row in check["stages"]] == [
        ("manifest", "skipped"), ("roles", "passed"), ("determinism", "skipped"),
    ]
    assert ("roles", "running") in updates
    assert backend.state()["self_check"] == check


def test_manifest_startup_mismatch_is_audited_and_blocks_inference(tmp_path):
    store = TelemetryStore()
    manifest = tmp_path / "trusted.json"
    manifest.write_text("not a manifest", encoding="utf-8")
    backend = NativeBackend(store, tmp_path, manifest, "private-tokenizer", "private-role-template")
    assert backend.state()["integrity"] == "mismatch" and not backend.state()["ready"]
    startup = store.events_after()[0]
    assert startup["kind"] == "startup" and startup["category"] == "MANIFEST_MISMATCH"
    assert startup["metrics"]["manifest_check_ms"] is not None
    result = backend.infer("ordinary request", "USER_UNTRUSTED", RuntimePolicy())
    assert result["status"] == "blocked" and result["metrics"]["prefill_ms"] is None
    assert backend.self_check(RuntimePolicy())["status"] == "failed"
    assert "private-tokenizer" not in store.export_jsonl()


@pytest.fixture
def native_fixture(tmp_path):
    from test_shieldtorch_qwen_roundtrip import _fixture

    tokenizers = pytest.importorskip("tokenizers")
    bundle, manifest, _, _ = _fixture(tmp_path, tied=True)
    vocab = {token: n for n, token in enumerate(("[UNK]", "<begin>", "<middle>", "<end>", "<reserved>",
                                                  "Hello", "world", ".", "You", "are", "a", "OK", "Please"))}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok.add_special_tokens(["<begin>", "<middle>", "<end>", "<reserved>"])
    tokenizer_path = tmp_path / "tokenizer.json"
    tok.save(str(tokenizer_path))
    template = tmp_path / "role-template.json"
    template.write_text(json.dumps({
        "vocab_size": len(vocab), "system_prefix": [1], "system_to_user": [2],
        "user_to_assistant": [3], "reserved_ids": [1, 2, 3, 4],
    }), encoding="utf-8")
    return bundle, manifest, tokenizer_path, template


def test_native_guard_profile_and_reverification(native_fixture):
    bundle, manifest, tokenizer, template = native_fixture
    store = TelemetryStore()
    backend = NativeBackend(store, bundle, manifest, tokenizer, template, prefill_seed=23982)
    status = backend.state()
    assert status["ready"] and status["integrity"] == "verified"
    assert status["layouts"] == {"vocab": False, "prefill": True}
    assert status["hardware"]["total_vram_mib"] is None
    assert store.events_after()[0]["kind"] == "startup"
    clean = backend.infer("Hello world", "USER_UNTRUSTED", RuntimePolicy(), max_new_tokens=2)
    assert clean["status"] == "passed" and isinstance(clean["output"], str)
    metrics = clean["metrics"]
    assert metrics["manifest_check_ms"] is None
    assert metrics["ttft_ms"] >= metrics["prefill_ms"] >= 0
    assert metrics["decode_ms"] >= 0 and metrics["peak_vram_mib"] is None
    assert metrics["output_tokens"] == 2 and backend.state()["hardware"]["kv_cache_mib"] > 0
    denied = backend.infer("Hello <reserved> world", "USER_UNTRUSTED", RuntimePolicy(), max_new_tokens=2)
    assert (denied["status"], denied["category"], denied["trigger"]) == (
        "blocked", "CONTROL_TOKEN_SPOOF", {"start": 6, "end": 16, "source": "user"},
    )
    filtered = backend.infer("Hello <reserved> world", "USER_UNTRUSTED", RuntimePolicy("strip"), max_new_tokens=2)
    assert filtered["status"] == "filtered" and filtered["output"] == clean["output"]
    assert "Hello" not in store.export_jsonl() and "<reserved>" not in store.export_jsonl()
    assert backend.self_check(RuntimePolicy())["status"] == "passed"
    config_path = bundle / "native_config.json"
    config_path.write_bytes(config_path.read_bytes() + b"\n")
    failed = backend.self_check(RuntimePolicy())
    assert failed["status"] == "failed"
    assert backend.state()["integrity"] == "mismatch" and not backend.state()["ready"]
    assert backend.infer("Hello world", "USER_UNTRUSTED", RuntimePolicy())["status"] == "blocked"


def test_native_tokenizer_failure_is_not_a_role_alarm(native_fixture, monkeypatch, tmp_path):
    bundle, manifest, tokenizer, template = native_fixture
    log = tmp_path / "logs" / "telemetry.jsonl"
    store = TelemetryStore(log_path=log)
    backend = NativeBackend(store, bundle, manifest, tokenizer, template)

    class UnavailableTokenizer:
        @staticmethod
        def encode(text, *, add_special_tokens):
            assert add_special_tokens is False
            raise RuntimeError(f"unavailable private codec: {text}")

    monkeypatch.setattr(backend, "_tokenizer", UnavailableTokenizer())
    monkeypatch.setattr(backend, "_generate", lambda *_: pytest.fail("unvalidated input reached generation"))
    result = backend.infer("ordinary local request", "USER_UNTRUSTED", RuntimePolicy(alarm=True))
    assert (result["category"], result["status"], result["trigger"], result["output"]) == (
        "INFERENCE_ERROR", "error", None, None,
    )
    assert [span["name"] for span in result["spans"]] == ["queue", "role_guard"]
    assert result["metrics"]["role_guard_ms"] >= 0
    assert result["metrics"]["prefill_ms"] is None
    assert "private codec" not in json.dumps(result)
    assert "private codec" not in log.read_text(encoding="utf-8")
    assert store.events_after()[-1]["category"] == "INFERENCE_ERROR"


@pytest.mark.parametrize(("text", "max_new_tokens"), [
    ("Hello " * 30, 2),  # framing and system payload push the total over the limit
    ("Hello " * 40, 2),  # raw user payload itself exceeds the input budget
    ("Hello", 32),       # generation budget leaves no room for even one input token
])
def test_native_context_limit_is_not_a_role_alarm(native_fixture, text, max_new_tokens):
    bundle, manifest, tokenizer, template = native_fixture
    store = TelemetryStore()
    backend = NativeBackend(store, bundle, manifest, tokenizer, template)
    result = backend.infer(text, "USER_UNTRUSTED", RuntimePolicy(alarm=True), max_new_tokens=max_new_tokens)
    assert (result["category"], result["status"], result["trigger"], result["output"]) == (
        "INFERENCE_ERROR", "error", None, None,
    )
    assert result["metrics"]["role_guard_ms"] >= 0
    assert result["metrics"]["prefill_ms"] is None
    assert store.events_after()[-1]["category"] == "INFERENCE_ERROR"


def test_native_rejects_incomplete_trusted_special_inventory(native_fixture):
    bundle, manifest, tokenizer, template = native_fixture
    data = json.loads(template.read_text(encoding="utf-8"))
    data["reserved_ids"].remove(4)
    template.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(BackendConfigurationError, match="all tokenizer special IDs"):
        NativeBackend(TelemetryStore(), bundle, manifest, tokenizer, template)


def test_device_info_treats_invalid_measurement_as_unavailable():
    meter = _GpuMeter("cpu")
    meter._query = lambda i: (100, 50)
    assert meter.snapshot() is None
    meter._query = lambda i: (0, 4 * 1024 * 1024)
    sample = meter.snapshot()
    assert sample is not None and sample.used_mib == 4
