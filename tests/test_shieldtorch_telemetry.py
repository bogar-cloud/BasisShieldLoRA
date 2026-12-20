"""Local observability schema, file handling, and SSE cursor behavior."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
import threading
import uuid

import pytest

from shieldtorch.telemetry import TelemetryStore, TelemetryValidationError


def _record(store, **kwargs):
    return store.record(**{"category": "PASSED", "status": "passed", **kwargs})


def test_record_safe_shape_and_detached_copies(tmp_path):
    path = tmp_path / "logs" / "telemetry.jsonl"
    store = TelemetryStore(capacity=3, log_path=path)
    request = str(uuid.uuid4())
    raw_span = {"name": "prefill", "start_ms": 12, "duration_ms": 9.5}
    trigger = {"source": "user", "start": 2, "end": 10}
    metrics = {"total_ms": 36.2, "output_tokens": 3}
    event = _record(store, request_uuid=request, spans=[raw_span], trigger=trigger, metrics=metrics)
    raw_span["name"] = "mutated input"
    trigger["end"] = 100
    metrics["output_tokens"] = 100
    event["spans"][0]["duration_ms"] = 100
    event["metrics"]["total_ms"] = 100
    row, = store.events_after()
    row["trigger"]["source"] = "mutated output"
    restored, = store.events_after()
    assert restored["request_uuid"] == request
    assert restored["seq"] == store.latest_seq == store.oldest_seq == 1
    assert datetime.fromisoformat(restored["timestamp"]).utcoffset().total_seconds() == 0
    assert restored["spans"] == [{"name": "prefill", "start_ms": 12, "duration_ms": 9.5}]
    assert restored["trigger"] == {"source": "user", "start": 2, "end": 10}
    assert restored["metrics"]["total_ms"] == 36.2
    assert restored["metrics"]["output_tokens"] == 3
    assert restored["metrics"]["peak_vram_mib"] is None
    assert restored["metrics"]["manifest_check_ms"] is None
    assert restored["metrics"]["ttft_ms"] is None
    assert path.read_text() == store.export_jsonl()
    assert json.loads(store.export_jsonl()) == restored
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600
        assert path.parent.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("bad", [
    {"category": "private text"},
    {"status": "private text"},
    {"kind": "private text"},
    {"request_uuid": "private text"},
    {"request_uuid": "12d0cfc7-f633-493c-afa0-BFEDC5621AEB"},
    {"metrics": {"raw_prompt": "private text"}},
    {"metrics": {"input_tokens": [7, 1, 0]}},
    {"metrics": {"output_tokens": True}},
    {"metrics": {"total_ms": float("nan")}},
    {"metrics": {"total_ms": float("inf")}},
    {"metrics": {"total_ms": -0.5}},
    {"metrics": {"total_ms": 10**400}},
    {"metrics": ["private text"]},
    {"spans": [{"name": "decode", "start_ms": 1, "duration_ms": "private text"}]},
    {"spans": [{"name": "encode", "start_ms": 1, "duration_ms": 2}]},
    {"spans": [{"name": "decode", "start_ms": 1, "duration_ms": 2, "text": "private text"}]},
    {"spans": [
        {"name": "decode", "start_ms": 1, "duration_ms": 2},
        {"name": "decode", "start_ms": 5, "duration_ms": 8},
    ]},
    {"trigger": {"start": 8, "end": 2, "source": "user"}},
    {"trigger": {"start": 0, "end": 1, "source": "private text"}},
    {"trigger": {"start": 0, "end": 1, "source": "system", "text": "private text"}},
])
def test_bad_event_metadata_never_reaches_disk_or_ring(tmp_path, bad):
    path = tmp_path / "logs" / "telemetry.jsonl"
    store = TelemetryStore(log_path=path)
    with pytest.raises(TelemetryValidationError):
        _record(store, **bad)
    assert store.latest_seq == 0
    assert store.oldest_seq is None
    assert store.events_after() == []
    assert store.export_jsonl() == ""
    assert path.read_bytes() == b""


def test_registration_kinds_and_filtered_status():
    store = TelemetryStore()
    request = uuid.uuid4()
    _record(store, category="MANIFEST_MISMATCH", status="blocked", kind="startup", request_uuid=request)
    _record(store, category="CONTROL_TOKEN_SPOOF", status="filtered", kind="self_check", request_uuid=request)
    assert [row["category"] for row in store.events_after()] == ["MANIFEST_MISMATCH", "CONTROL_TOKEN_SPOOF"]
    assert [row["request_uuid"] for row in store.events_after()] == [str(request)] * 2
    assert [row["kind"] for row in store.events_after()] == ["startup", "self_check"]
    assert [row["status"] for row in store.events_after()] == ["blocked", "filtered"]


def test_ring_cursor_orders_oldest_retained_page_and_timeout():
    store = TelemetryStore(capacity=4)
    for _ in range(10):
        _record(store)
    assert store.latest_seq == 10
    assert store.oldest_seq == 7
    assert [row["seq"] for row in store.events_after(limit=2)] == [7, 8]
    assert [row["seq"] for row in store.events_after(8)] == [9, 10]
    assert [row["seq"] for row in store.wait_after(6, timeout=0, limit=1)] == [7]
    assert store.wait_after(10, timeout=0.01) == []
    with pytest.raises(TelemetryValidationError):
        store.events_after(-1)
    with pytest.raises(TelemetryValidationError):
        store.wait_after(0, timeout=301)


def test_cursor_wakes_and_concurrent_writes_remain_unique(tmp_path):
    path = tmp_path / "logs" / "telemetry.jsonl"
    store = TelemetryStore(capacity=64, log_path=path)
    started = threading.Event()

    def reader():
        started.set()
        return store.wait_after(22, timeout=2)

    with ThreadPoolExecutor(max_workers=8) as pool:
        future = pool.submit(reader)
        assert started.wait(1)
        events = list(pool.map(lambda _: _record(store), range(48)))
        read = future.result(timeout=3)
    assert read and all(row["seq"] > 22 for row in read)
    assert sorted(row["seq"] for row in events) == list(range(1, 49))
    user_requests = [row["request_uuid"] for row in events]
    assert len(set(user_requests)) == 48
    assert all(uuid.UUID(value).version == 4 for value in user_requests)
    assert [json.loads(line)["seq"] for line in path.read_text().splitlines()] == list(range(1, 49))


def test_jsonl_rotates_and_export_does_not_read_old_or_foreign_rows(tmp_path):
    path = tmp_path / "logs" / "telemetry.jsonl"
    store = TelemetryStore(capacity=3, log_path=path, max_log_bytes=1024)
    for _ in range(11):
        _record(store)
    archive = path.with_name(path.name + ".1")
    assert 0 < archive.stat().st_size <= 1024
    assert 0 < path.stat().st_size <= 1024
    retained = [json.loads(line)["seq"] for line in store.export_jsonl().splitlines()]
    assert retained == [9, 10, 11]
    disk_events = [
        json.loads(line)["seq"]
        for file in (archive, path) for line in file.read_text().splitlines()
    ]
    assert disk_events == sorted(set(disk_events)) and disk_events[-1] == 11
    if os.name == "posix":
        assert archive.stat().st_mode & 0o777 == 0o600
    restarted = TelemetryStore(capacity=3, log_path=path, max_log_bytes=1024)
    assert restarted.latest_seq == 0 and restarted.export_jsonl() == ""


@pytest.mark.skipif(os.name != "posix", reason="POSIX symlink and mode checks")
def test_unsafe_disk_destination_is_refused_and_interrupted_sink_does_not_fail_record(tmp_path):
    log_dir = tmp_path / "logs"
    log_dir.mkdir(mode=0o700)
    path = log_dir / "telemetry.jsonl"
    outside = tmp_path / "untouched"
    outside.write_bytes(b"untouched")
    path.symlink_to(outside)
    with pytest.raises(OSError):
        TelemetryStore(log_path=path)
    assert outside.read_bytes() == b"untouched"
    path.unlink()
    path.write_text("")
    path.chmod(0o644)
    with pytest.raises(OSError, match="private regular file"):
        TelemetryStore(log_path=path)
    path.chmod(0o600)
    store = TelemetryStore(log_path=path)
    path.unlink()
    path.symlink_to(outside)
    _record(store)
    assert store.latest_seq == 1
    assert store.dropped_file_records == 1
    assert outside.read_bytes() == b"untouched"


@pytest.mark.skipif(os.name != "posix", reason="POSIX mode checks")
def test_writable_by_others_log_parent_is_refused(tmp_path):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    log_dir.chmod(0o777)
    with pytest.raises(OSError, match="not safely writable"):
        TelemetryStore(log_path=log_dir / "telemetry.jsonl")
    assert not list(log_dir.iterdir())
