"""Pack, verify, and exercise a real keyed FP16 Qwen2 over local HTTP/SSE."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import http.client
import json
import os
from pathlib import Path
import threading
import time

import pytest

from dashboard.backend import NativeBackend, _OPERATOR_USER, _SYSTEM
from dashboard.server import CommandCenter, CommandCenterServer
from shieldtorch.arena import ArenaManifest
from shieldtorch.manifest import BundleManifest
from shieldtorch.pack_qwen2 import pack_qwen2
from shieldtorch.telemetry import TelemetryStore
from test_dashboard_server import _Client
from test_shieldtorch_qwen_roundtrip import _core, _reference, _snapshot, np

_KEY = b"integration-fixture-vocab-key-32B"
_SEED = 23982
_BUDGET = 3
_USER = "USER_UNTRUSTED"
_SYSTEM_ROLE = "SYSTEM_TRUSTED"
_WORDS = (
    "[UNK]", "<begin>", "<middle>", "<end>", "<reserved>",
    "Hello", "world", ".", "You", "are", "a", "OK", "Please",
)


@pytest.fixture(params=["cpu", "cuda:0"], ids=["cpu", "cuda"])
def device(request) -> str:
    if request.param == "cuda:0":
        available = getattr(_core, "cuda_available", None)
        if not callable(available) or not available(0):
            message = "native CUDA build and visible CUDA device 0 are required"
            if os.environ.get("SHIELDTORCH_REQUIRE_CUDA") == "1":
                pytest.fail(message)
            pytest.skip(message)
    return request.param


def _make_bundle(tmp_path: Path, *, tied: bool):
    if os.name != "posix":
        pytest.skip("keyed FP16 fixture uses the POSIX 0600 packer path")
    try:
        import tokenizers as tokenizer_library
    except ImportError:
        tokenizer_library = None
    if not callable(getattr(getattr(tokenizer_library, "Tokenizer", None), "encode", None)):
        message = "dashboard native mode requires classic tokenizers>=0.21,<1"
        if any(os.environ.get(flag) == "1" for flag in (
            "SHIELDTORCH_REQUIRE_NATIVE", "SHIELDTORCH_REQUIRE_CUDA",
        )):
            pytest.fail(message)
        pytest.skip(message)
    source = tmp_path / "source"
    cfg, weights = _snapshot(source, tied=tied)
    source_manifest = BundleManifest.from_root(source, ("config.json", "model.safetensors")).to_bytes()
    source_digest = hashlib.sha256(source_manifest).hexdigest()
    key_path = tmp_path / "e2e-vocabulary.key"
    fd = os.open(key_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(_KEY)
    root = tmp_path / "packed"
    manifest = pack_qwen2(
        source, root, dtype="float16", vocab_key_file=key_path,
        vocab_source_digest_hex=source_digest,
    )
    # The dashboard receives only the separately staged expected manifest.
    trusted = tmp_path / "trusted.json"
    trusted.write_bytes(manifest.read_bytes())
    config = json.loads((root / "native_config.json").read_bytes())
    arena = ArenaManifest.from_bytes((root / config["arena_manifest"]).read_bytes())
    assert config["vocab_layout"]["source_manifest_sha256"] == source_digest
    assert (config["embedding_slot"] == config["lm_head_slot"]) is tied
    assert arena.exact_byte_size == (root / "weights.shield").stat().st_size
    assert all(tensor.dtype == "float16" for tensor in arena.tensors)

    vocab = {token: index for index, token in enumerate(_WORDS)}
    tok = tokenizer_library.Tokenizer(tokenizer_library.models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizer_library.pre_tokenizers.Whitespace()
    assert tok.add_special_tokens(list(_WORDS[1:5])) == 4
    tokenizer_file = tmp_path / "tokenizer.json"
    tok.save(str(tokenizer_file))
    template = tmp_path / "role-template.json"
    template.write_text(json.dumps({
        "vocab_size": len(vocab), "system_prefix": [1], "system_to_user": [2],
        "user_to_assistant": [3], "reserved_ids": [1, 2, 3, 4],
    }), encoding="utf-8")
    return root, trusted, tokenizer_file, template, key_path, cfg, weights, tok


def _oracle(cfg, weights, tok, text: str, role: str):
    """Predict the output from canonical FP16 weights and the simple fixture framing."""
    system, user = (text, _OPERATOR_USER) if role == _SYSTEM_ROLE else (_SYSTEM, text)
    system_ids = tok.encode(system, add_special_tokens=False).ids
    user_ids = tok.encode(user, add_special_tokens=False).ids
    prompt = [1, *system_ids, 2, *user_ids, 3]
    ids = np.asarray([prompt], dtype=np.int64)
    rounded = {name: array.astype(np.float16).astype(np.float64) for name, array in weights.items()}
    for _ in range(_BUDGET):
        row = _reference(cfg, rounded, ids)[0, -1]
        best_two = np.partition(row, -2)[-2:]
        # Ensure comparison is against a stable greedy decision, including CUDA.
        assert best_two[1] - best_two[0] > 1e-3
        ids = np.concatenate((ids, np.asarray([[int(np.argmax(row))]], dtype=np.int64)), axis=1)
    return len(prompt), tok.decode(ids[0, len(prompt):].tolist(), skip_special_tokens=True)


def _self_check(client: _Client, expected: str) -> dict:
    status, launched = client.mutate("POST", "/api/self-check", {})
    assert status == 202
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        status, current = client.json("GET", "/api/self-check")
        assert status == 200 and current["run_id"] == launched["run_id"]
        if current["status"] in {"passed", "failed"}:
            assert current["status"] == expected, current
            return current
        time.sleep(0.01)
    pytest.fail("native self-check did not finish")


@contextmanager
def _after(client: _Client, seq: int):
    conn = http.client.HTTPConnection("127.0.0.1", client.port, timeout=5)
    try:
        # A browser reconnects with Last-Event-ID. Open this before generation
        # and verify that it receives the newly recorded trace (not history).
        conn.request("GET", "/api/events?after=0", headers={"Last-Event-ID": str(seq)})
        resp = conn.getresponse()
        assert resp.status == 200
        assert resp.getheader("Content-Type").startswith("text/event-stream")
        assert resp.readline() == b"retry: 1500\n"
        assert resp.readline() == b": connected\n"
        assert resp.readline() == b"\n"
        yield resp
    finally:
        conn.close()


def _next_event(resp, seq: int) -> dict:
    for _ in range(8):
        line = resp.readline()
        if line.startswith(b"id: "):
            assert int(line[4:]) == seq
            assert resp.readline() == b"event: trace\n"
            data = resp.readline()
            assert data.startswith(b"data: ")
            event = json.loads(data[6:])
            assert event["seq"] == seq
            assert resp.readline() == b"\n"
            return event
        assert line in {b": heartbeat\n", b"\n"}
    pytest.fail("timed out waiting for an SSE trace")


@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
def test_full_fp16_keyed_native_http_sse_and_self_check(device, tied, tmp_path):
    root, trusted, tokenizer_file, template, key_file, cfg, weights, tokenizer = _make_bundle(
        tmp_path, tied=tied,
    )
    log = tmp_path / "logs" / "telemetry.jsonl"
    store = TelemetryStore(log_path=log)
    backend = NativeBackend(
        store, root, trusted, tokenizer_file, template, device=device, key_file=key_file,
        prefill_seed=_SEED,
    )
    with CommandCenterServer(CommandCenter(backend, store), 0) as server:
        server_loop = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True,
        )
        server_loop.start()
        try:
            client = _Client(server)
            snapshot = client.state()
            model_state = snapshot["backend"]
            assert model_state["ready"] and model_state["integrity"] == "verified"
            assert model_state["mode"] == "native" and model_state["device"] == device
            assert model_state["manifest_sha256"] == hashlib.sha256(trusted.read_bytes()).hexdigest()
            assert model_state["layouts"] == {"vocab": True, "prefill": True}
            assert snapshot["policy"] == {"role_policy": "reject", "alarm": False}
            startup, = snapshot["events"]
            assert startup["kind"] == "startup" and startup["category"] == "PASSED"
            assert startup["metrics"]["manifest_check_ms"] > 0

            original = {"text": "Hello world", "role": _USER, "max_new_tokens": _BUDGET}
            expected_tokens, expected_output = _oracle(cfg, weights, tokenizer, original["text"], _USER)
            with _after(client, startup["seq"]) as response:
                status, first = client.mutate("POST", "/api/infer", original)
                assert status == 200 and first["status"] == "passed"
                assert first["output"] == expected_output
                event = _next_event(response, startup["seq"] + 1)
                assert event == {key: value for key, value in first.items() if key != "output"}

            metrics = first["metrics"]
            assert first["kind"] == "inference"
            assert metrics["input_tokens"] == expected_tokens and metrics["output_tokens"] == _BUDGET
            assert metrics["manifest_check_ms"] is None  # uses already-verified snapshot
            assert metrics["role_guard_ms"] > 0 and metrics["prefill_ms"] > 0 and metrics["decode_ms"] > 0
            assert metrics["total_ms"] >= metrics["ttft_ms"] >= metrics["prefill_ms"]
            assert metrics["tokens_per_s"] > 0
            spans = {item["name"]: item for item in first["spans"]}
            assert {"queue", "role_guard", "prefill", "decode"} <= spans.keys()
            assert spans["prefill"]["start_ms"] + metrics["prefill_ms"] == pytest.approx(metrics["ttft_ms"])
            assert spans["decode"]["start_ms"] == pytest.approx(metrics["ttft_ms"])
            assert metrics["ttft_ms"] + metrics["decode_ms"] <= metrics["total_ms"]
            hardware = client.state()["backend"]["hardware"]
            assert hardware["arena_mib"] > 0 and hardware["kv_cache_mib"] > 0
            if device == "cuda:0":
                assert 0 < metrics["peak_vram_mib"] <= hardware["total_vram_mib"]
                assert hardware["source"] == "cuda-sampled"
            else:
                assert metrics["peak_vram_mib"] is None and hardware["total_vram_mib"] is None

            first_id = first["request_uuid"]
            draft = {"mode": "draft", "request_uuid": first_id}
            assert client.json("POST", "/api/replay", payload=draft)[0] == 403
            assert client.mutate("POST", "/api/replay", draft) == (200, {"request_uuid": first_id, **original})
            status, repeated = client.mutate("POST", "/api/replay", {"request_uuid": first_id})
            assert status == 200 and repeated["request_uuid"] != first_id
            assert repeated["output"] == expected_output and repeated["status"] == "passed"
            edited_text = "Please Hello"
            status, edited = client.mutate("POST", "/api/replay", {
                "request_uuid": first_id, "text": edited_text, "role": _SYSTEM_ROLE,
            })
            assert status == 200 and edited["status"] == "passed"
            assert edited["output"] == _oracle(cfg, weights, tokenizer, edited_text, _SYSTEM_ROLE)[1]
            assert len({first_id, repeated["request_uuid"], edited["request_uuid"]}) == 3

            guarded_text = "Hello <reserved> world"
            guarded_request = {**original, "text": guarded_text}
            status, denied = client.mutate("POST", "/api/infer", guarded_request)
            assert status == 200
            assert (denied["status"], denied["category"], denied["trigger"]) == (
                "blocked", "CONTROL_TOKEN_SPOOF", {"start": 6, "end": 16, "source": "user"},
            )
            assert denied["output"] is None and denied["metrics"]["prefill_ms"] is None
            assert client.mutate("PATCH", "/api/policy", {"role_policy": "strip", "alarm": True}) == (
                200, {"policy": {"role_policy": "strip", "alarm": True}},
            )
            status, filtered = client.mutate("POST", "/api/replay", {"request_uuid": denied["request_uuid"]})
            assert status == 200 and filtered["status"] == "filtered"
            assert filtered["category"] == "CONTROL_TOKEN_SPOOF" and filtered["output"] == expected_output
            assert filtered["trigger"] == denied["trigger"]

            check = _self_check(client, "passed")
            assert {row["name"]: row["status"] for row in check["stages"]} == {
                "manifest": "passed", "roles": "passed", "determinism": "passed",
            }
            # Ordinary same-size corruption in a disposable copy verifies the
            # digest, not only the expected byte length. No run follows failure.
            path = root / "weights.shield"
            with path.open("r+b") as stream_file:
                value = stream_file.read(1)
                assert value
                stream_file.seek(0)
                stream_file.write(bytes([value[0] ^ 1]))
            failed = _self_check(client, "failed")
            assert {row["name"]: row["status"] for row in failed["stages"]} == {
                "manifest": "failed", "roles": "skipped", "determinism": "skipped",
            }
            status, locked = client.mutate("POST", "/api/infer", original)
            assert status == 200 and locked["category"] == "MANIFEST_MISMATCH"
            assert locked["status"] == "blocked" and locked["output"] is None
            assert locked["metrics"]["prefill_ms"] is None

            final = client.state()
            assert final["backend"]["integrity"] == "mismatch"
            assert not final["backend"]["ready"]
            by_uuid = {event["request_uuid"]: event for event in final["events"]}
            assert by_uuid[check["request_uuid"]]["metrics"]["manifest_check_ms"] > 0
            assert by_uuid[failed["request_uuid"]]["category"] == "MANIFEST_MISMATCH"
            status, headers, exported = client.request("GET", "/api/export")
            assert status == 200 and headers["Content-Type"].startswith("application/x-ndjson")
            assert [json.loads(row) for row in exported.splitlines()] == final["events"]
            assert log.read_bytes() == exported
            assert all("text" not in event and "output" not in event for event in final["events"])
            for serialized in (json.dumps(final), exported.decode(), log.read_text(encoding="utf-8")):
                for private in (original["text"], edited_text, guarded_text, _KEY.decode(), str(root)):
                    assert private not in serialized
        finally:
            server.shutdown()
            server_loop.join(timeout=3)
            assert not server_loop.is_alive()
