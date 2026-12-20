"""Loopback HTTP contract and privacy tests, independent of native inference."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import threading
import time

import pytest

from dashboard.server import CommandCenter, CommandCenterServer, main
from shieldtorch.telemetry import TelemetryStore


class _Backend:
    def __init__(self, store):
        self.store = store
        self.check_entered = threading.Event()
        self.finish_check = threading.Event()

    def state(self):
        return {"mode": "fixture", "ready": True}

    def infer(self, text, role, policy, *, max_new_tokens):
        result = self.store.record(
            category="PASSED", status="passed",
            spans=[{"name": "prefill", "start_ms": 1.0, "duration_ms": 2.0}],
            metrics={"total_ms": 4.0, "prefill_ms": 2.0, "output_tokens": 1},
        )
        return {**result, "output": f"{role} ({policy.role_policy}, {max_new_tokens}): {text}"}

    def self_check(self, policy, progress):
        progress("manifest", "passed")
        progress("roles", "running")
        self.check_entered.set()
        assert self.finish_check.wait(3)
        progress("roles", "passed")
        progress("determinism", "passed")
        event = self.store.record(category="PASSED", status="passed", kind="self_check")
        return {
            "status": "passed", "request_uuid": event["request_uuid"],
            "stages": [{"name": "determinism", "status": "passed", "message": "unpublished detail"}],
        }


class _Client:
    def __init__(self, httpd):
        self.port = httpd.server_address[1]
        self.origin = f"http://127.0.0.1:{self.port}"
        self.token = ""

    def request(self, method, path, *, payload=None, raw=None, headers=None, authorized=False):
        headers = {} if headers is None else dict(headers)
        if payload is not None:
            raw = json.dumps(payload).encode("utf-8")
        if raw is not None:
            headers.setdefault("Content-Type", "application/json")
        if authorized:
            headers.setdefault("Origin", self.origin)
            headers.setdefault("X-Command-Center-Token", self.token)
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            connection.request(method, path, body=raw, headers=headers)
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def json(self, method, path, **options):
        status, _headers, data = self.request(method, path, **options)
        return status, json.loads(data)

    def state(self):
        status, result = self.json("GET", "/api/state")
        assert status == 200
        self.token = result["csrf_token"]
        return result

    def mutate(self, method, path, payload, **kwargs):
        return self.json(method, path, payload=payload, authorized=True, **kwargs)


@pytest.fixture()
def server(tmp_path):
    logs = tmp_path / "log" / "telemetry.jsonl"
    assets = tmp_path / "static"
    assets.mkdir()
    (assets / "index.html").write_text("<html>Dashboard fixture</html>", encoding="utf-8")
    (assets / "widget.js").write_text("export const ready = true;", encoding="utf-8")
    (assets / "jetbrains-mono.woff2").write_bytes(b"test font data")
    store = TelemetryStore(log_path=logs)
    backend = _Backend(store)
    with CommandCenterServer(CommandCenter(backend, store), 0, static_root=assets) as httpd:
        task = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        task.start()
        try:
            yield _Client(httpd), backend, logs
        finally:
            backend.finish_check.set()
            httpd.shutdown()
            task.join(timeout=3)


def test_same_origin_and_bootstrap_token_required_for_mutations(server):
    client, _, _ = server
    original = client.state()
    assert original["policy"] == {"role_policy": "reject", "alarm": False}
    patch = {"role_policy": "strip", "alarm": True}
    for options in (
        {},
        {"headers": {"Origin": client.origin}},
        {"headers": {"X-Command-Center-Token": client.token}},
        {"headers": {"Origin": client.origin, "X-Command-Center-Token": "invalid"}},
        {"headers": {"Origin": "https://example.invalid", "X-Command-Center-Token": client.token}},
    ):
        status, headers, _ = client.request("PATCH", "/api/policy", payload=patch, **options)
        assert status == 403
        assert "Access-Control-Allow-Origin" not in headers
    assert client.state()["policy"] == original["policy"]
    assert client.mutate("PATCH", "/api/policy", patch) == (200, {"policy": patch})
    assert client.state()["policy"] == patch


@pytest.mark.parametrize(
    "headers", [
        {"Host": "example.invalid"},
        {"Host": "127.0.0.1"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Origin": "https://example.invalid"},
    ],
)
def test_loopback_and_read_origin_validation(server, headers):
    client, _, _ = server
    status, actual, _ = client.request("GET", "/api/state", headers=headers)
    assert status == 403
    assert "Access-Control-Allow-Origin" not in actual


def test_private_replay_draft_and_run_never_put_prompt_in_traces(server):
    client, _, logs = server
    client.state()
    original = {"text": "Private text 🗝", "role": "SYSTEM_TRUSTED", "max_new_tokens": 6}
    status, first = client.mutate("POST", "/api/infer", original)
    assert status == 200 and first["output"].endswith(original["text"])
    first_id = first["request_uuid"]
    draft = {"mode": "draft", "request_uuid": first_id}
    assert client.json("POST", "/api/replay", payload=draft)[0] == 403
    assert client.mutate("POST", "/api/replay", draft) == (200, {"request_uuid": first_id, **original})
    edited = {"request_uuid": first_id, "text": "Edited text", "role": "USER_UNTRUSTED"}
    status, second = client.mutate("POST", "/api/replay", edited)
    assert status == 200
    assert second["request_uuid"] != first_id
    assert second["output"] == "USER_UNTRUSTED (reject, 6): Edited text"

    snapshot = client.state()
    assert snapshot["latest_seq"] == 2
    assert snapshot["replayable"] == [first_id, second["request_uuid"]]
    state_text = json.dumps(snapshot)
    status, headers, exported = client.request("GET", "/api/export")
    assert status == 200 and headers["Content-Disposition"] == 'attachment; filename="telemetry.jsonl"'
    assert headers["Content-Type"].startswith("application/x-ndjson")
    assert [json.loads(row) for row in exported.splitlines()] == snapshot["events"]
    for raw in (state_text, exported.decode(), logs.read_text()):
        assert "Private text" not in raw and "Edited text" not in raw and '"output"' not in raw


def test_replay_can_be_disabled_in_memory():
    store = TelemetryStore()
    service = CommandCenter(_Backend(store), store, enable_replay=False)
    first = service.infer({"text": "not stored", "role": "USER_UNTRUSTED"})
    state = service.state()
    assert state["replayable"] == []
    assert state["replay_enabled"] is False
    assert state["telemetry"] == {"disk_enabled": False, "dropped_file_records": 0}
    # Public HTTP routes reuse this method and map its static rejection to 404.
    with pytest.raises(Exception, match="no longer in memory") as err:
        service.replay({"request_uuid": first["request_uuid"]})
    assert err.value.status == 404


def test_state_reports_degraded_disk_audit_without_exposing_destination(server):
    client, _, logs = server
    assert client.state()["telemetry"] == {"disk_enabled": True, "dropped_file_records": 0}
    # Replace only the isolated fixture's empty destination with a directory;
    # the configured audit sink now refuses appends, but the live ring works.
    logs.unlink()
    logs.mkdir()
    private_text = "not file telemetry"
    status, recorded = client.mutate("POST", "/api/infer", {"text": private_text, "role": "USER_UNTRUSTED"})
    assert status == 200 and recorded["seq"] == 1
    state = client.state()
    assert state["telemetry"] == {"disk_enabled": True, "dropped_file_records": 1}
    assert state["events"][0]["request_uuid"] == recorded["request_uuid"]
    status, _, export = client.request("GET", "/api/export")
    assert status == 200 and json.loads(export)["request_uuid"] == recorded["request_uuid"]
    for data in (json.dumps(state), export.decode("utf-8")):
        assert str(logs) not in data and private_text not in data


def test_sse_stream_resumes_after_last_event_id(server):
    client, _, _ = server
    client.state()
    for text in ("unlogged first prompt", "unlogged requested prompt"):
        assert client.mutate("POST", "/api/infer", {"text": text, "role": "USER_UNTRUSTED"})[0] == 200
    connection = http.client.HTTPConnection("127.0.0.1", client.port, timeout=5)
    try:
        # Browser-supplied Last-Event-ID takes precedence over startup cursor.
        connection.request("GET", "/api/events?after=0", headers={"Last-Event-ID": "1"})
        response = connection.getresponse()
        assert response.status == 200
        assert response.getheader("Content-Type").startswith("text/event-stream")
        assert response.readline() == b"retry: 1500\n"
        assert response.readline() == b": connected\n"
        assert response.readline() == b"\n"
        assert response.readline() == b"id: 2\n"
        assert response.readline() == b"event: trace\n"
        line = response.readline()
        assert b"unlogged" not in line
        assert json.loads(line.removeprefix(b"data: "))["seq"] == 2
    finally:
        connection.close()


def test_async_self_check_progress_includes_only_safe_fields(server):
    client, backend, _ = server
    client.state()
    status, started = client.mutate("POST", "/api/self-check", {})
    assert status == 202
    assert backend.check_entered.wait(2)
    status, partial = client.json("GET", "/api/self-check")
    assert status == 200 and partial["status"] == "running"
    assert partial["run_id"] == started["run_id"]
    assert {row["name"]: row["status"] for row in partial["stages"]} == {
        "manifest": "passed", "roles": "running", "determinism": "waiting",
    }
    assert client.mutate("POST", "/api/self-check", {})[0] == 409
    assert client.mutate("POST", "/api/infer", {"text": "test", "role": "USER_UNTRUSTED"})[0] == 409
    backend.finish_check.set()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        status, finished = client.json("GET", "/api/self-check")
        if finished["status"] == "passed":
            break
        time.sleep(0.01)
    assert status == 200 and finished["status"] == "passed"
    assert all(set(row) == {"name", "status"} for row in finished["stages"])
    assert "unpublished detail" not in json.dumps(finished)


@pytest.mark.parametrize(
    ("body", "headers", "expected"), [
        (b'{"text":"a","text":"b","role":"USER_UNTRUSTED"}', {}, 400),
        (b'{"text":"hi","role":"USER_UNTRUSTED","max_new_tokens":true}', {}, 400),
        (b'{"text":"hi","role":"USER_UNTRUSTED","max_new_tokens":NaN}', {}, 400),
        (b'[]', {}, 400),
        (b'{}', {"Content-Type": "text/plain"}, 415),
        (b'{}', {"Content-Length": "999999"}, 413),
    ],
)
def test_bad_request_bodies_fail_before_mutation(server, body, headers, expected):
    client, _, _ = server
    client.state()
    status, _, _ = client.request("POST", "/api/infer", raw=body, headers=headers, authorized=True)
    assert status == expected
    assert client.state()["events"] == []


def test_static_assets_have_exact_media_types_and_security_headers(server):
    client, _, _ = server
    status, headers, data = client.request("GET", "/")
    assert status == 200 and b"Dashboard fixture" in data
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert "font-src 'self'" in headers["Content-Security-Policy"]
    assert "unsafe-inline" not in headers["Content-Security-Policy"]
    status, headers, data = client.request("HEAD", "/static/widget.js")
    assert status == 200 and data == b"" and int(headers["Content-Length"]) > 0
    status, headers, data = client.request("GET", "/static/jetbrains-mono.woff2")
    assert status == 200 and headers["Content-Type"] == "font/woff2"
    assert data == b"test font data"
    assert client.request("GET", "/static/unknown.js")[0] == 404


def test_cli_refuses_incomplete_native_flags_before_loading():
    with pytest.raises(SystemExit) as exc:
        main(["--native", "--bundle", str(Path("one"))])
    assert exc.value.code == 2
