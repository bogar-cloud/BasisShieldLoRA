"""Bounded local observability records for the Command Center.

The store accepts an allowlist of event labels, numbers and half-open original
character offsets. It never accepts prompt text, token values, model output,
keys, paths, or exception messages. The live cursor is local to this process;
previous on-disk records are not loaded into the live ring. A file destination
is optional; it is intended to have one service writer. Rotation keeps one
archive beside the current file. Export reads the validated in-memory ring,
not arbitrary bytes from an existing log file.
"""
from __future__ import annotations

import copy
from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import stat
import threading
import uuid
from typing import Final

__all__ = ["TelemetryStore", "TelemetryValidationError"]


class TelemetryValidationError(ValueError):
    """Invalid or unsupported trace metadata."""


_MAX_INTEGER: Final = (1 << 53) - 1  # Safe when rendered in a browser.
_MAX_NUMBER: Final = 1e15
_MAX_CAPACITY: Final = 16384
_MAX_TRIGGER_OFFSET: Final = 1_000_000
_CATEGORIES: Final = frozenset({
    "PASSED", "ROLE_BOUNDARY_VIOLATION", "CONTROL_TOKEN_SPOOF",
    "MANIFEST_MISMATCH", "INFERENCE_ERROR",
})
_STATUSES: Final = frozenset({"passed", "blocked", "filtered", "error"})
_KINDS: Final = frozenset({"inference", "startup", "self_check"})
_SPAN_NAMES: Final = frozenset({
    "queue", "manifest_check", "role_guard", "tokenize", "prefill", "decode",
    "determinism",
})
_METRIC_KEYS: Final = (
    "total_ms", "manifest_check_ms", "role_guard_ms", "prefill_ms", "decode_ms",
    "ttft_ms", "input_tokens", "output_tokens", "tokens_per_s", "peak_vram_mib",
)
_COUNT_KEYS: Final = frozenset({"input_tokens", "output_tokens"})


def _choice(value: object, values: frozenset[str], field: str) -> str:
    if type(value) is not str or value not in values:
        raise TelemetryValidationError(f"unsupported telemetry {field}")
    return value


def _integer(value: object, field: str, *, minimum: int = 0, maximum: int = _MAX_INTEGER) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise TelemetryValidationError(f"invalid telemetry {field}")
    return value


def _number(value: object, field: str) -> int | float:
    # Validate range before math.isfinite so oversized Python integers are safe.
    if type(value) not in (int, float) or not 0 <= value <= _MAX_NUMBER or not math.isfinite(value):
        raise TelemetryValidationError(f"invalid telemetry {field}")
    return value


def _strict_mapping(value: object, fields: frozenset[str], field: str, *, exact: bool) -> dict:
    if not isinstance(value, Mapping) or len(value) > len(fields):
        raise TelemetryValidationError(f"invalid telemetry {field} shape")
    snapshot = dict(value)
    keys = snapshot.keys()
    if any(type(key) is not str for key in keys) or (keys != fields if exact else not keys <= fields):
        raise TelemetryValidationError(f"unsupported telemetry {field} fields")
    return snapshot


def _metrics(value: Mapping | None) -> dict:
    known = {} if value is None else _strict_mapping(value, frozenset(_METRIC_KEYS), "metrics", exact=False)
    result = dict.fromkeys(_METRIC_KEYS)
    for name, amount in known.items():
        if amount is not None:
            result[name] = (
                _integer(amount, name) if name in _COUNT_KEYS else _number(amount, name)
            )
    return result


def _spans(values: Sequence[Mapping]) -> list[dict]:
    if not isinstance(values, (tuple, list)) or len(values) > len(_SPAN_NAMES):
        raise TelemetryValidationError("invalid telemetry spans")
    result, seen = [], set()
    for item in values:
        span = _strict_mapping(item, frozenset({"name", "start_ms", "duration_ms"}), "span", exact=True)
        name = _choice(span["name"], _SPAN_NAMES, "span name")
        if name in seen:
            raise TelemetryValidationError("duplicate telemetry span")
        seen.add(name)
        result.append({
            "name": name,
            "start_ms": _number(span["start_ms"], "span start"),
            "duration_ms": _number(span["duration_ms"], "span duration"),
        })
    return result


def _trigger(value: Mapping | None) -> dict | None:
    if value is None:
        return None
    item = _strict_mapping(value, frozenset({"start", "end", "source"}), "trigger", exact=True)
    source = _choice(item["source"], frozenset({"user", "system"}), "trigger source")
    start = _integer(item["start"], "trigger start", maximum=_MAX_TRIGGER_OFFSET)
    end = _integer(item["end"], "trigger end", minimum=start + 1, maximum=_MAX_TRIGGER_OFFSET)
    return {"start": start, "end": end, "source": source}


def _request_uuid(value: str | uuid.UUID | None) -> str:
    if value is None:
        return str(uuid.uuid4())
    if type(value) is uuid.UUID:
        return str(value)
    try:
        if type(value) is str and len(value) == 36 and str(uuid.UUID(value)) == value:
            return value
    except ValueError:
        pass
    raise TelemetryValidationError("invalid telemetry request UUID")


def _json_line(event: dict) -> str:
    return json.dumps(event, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n"


def _owned(info: os.stat_result) -> bool:
    return not hasattr(os, "geteuid") or info.st_uid == os.geteuid()


def _validate_dir(info: os.stat_result) -> None:
    if not stat.S_ISDIR(info.st_mode) or not _owned(info) or (
        os.name == "posix" and bool(info.st_mode & 0o022)
    ):
        raise OSError("telemetry log directory is not safely writable")


def _validate_file(info: os.stat_result, size_limit: int) -> None:
    if not stat.S_ISREG(info.st_mode) or not _owned(info) or info.st_nlink != 1 or (
        os.name == "posix" and bool(info.st_mode & 0o077)
    ):
        raise OSError("telemetry file is not a private regular file")
    if info.st_size > size_limit:
        raise OSError("existing telemetry file exceeds its configured size bound")


class _JsonlSink:
    """Optional POSIX-private JSONL file; ACLs on Windows are operator-managed."""

    def __init__(self, path: str | os.PathLike, max_bytes: int):
        self._path = Path(path).absolute()
        if self._path.name in {"", ".", ".."}:
            raise ValueError("telemetry log requires a filename")
        self._parent = self._path.parent
        self._archive = self._path.with_name(self._path.name + ".1")
        self._max_bytes = max_bytes
        self._parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self._directory() as directory:
            self._check_archive(directory)
            fd = self._open_current(directory)
            os.close(fd)

    @contextmanager
    def _directory(self):
        if os.name == "posix":
            fd = os.open(
                self._parent,
                os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
            )
            try:
                _validate_dir(os.fstat(fd))
                yield fd
            finally:
                os.close(fd)
        else:
            _validate_dir(self._parent.lstat())
            yield None

    def _check_archive(self, directory: int | None) -> None:
        try:
            if directory is None:
                info = self._archive.lstat()
            else:
                info = os.stat(self._archive.name, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            return
        _validate_file(info, self._max_bytes)

    def _open_current(self, directory: int | None) -> int:
        flags = (
            os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        )
        if directory is None:
            try:
                _validate_file(self._path.lstat(), self._max_bytes)
            except FileNotFoundError:
                pass
            fd = os.open(self._path, flags, 0o600)
        else:
            fd = os.open(self._path.name, flags, 0o600, dir_fd=directory)
        try:
            _validate_file(os.fstat(fd), self._max_bytes)
        except OSError:
            os.close(fd)
            raise
        return fd

    def append(self, line: bytes) -> None:
        if len(line) > self._max_bytes:
            raise OSError("telemetry record exceeds file rotation limit")
        with self._directory() as directory:
            fd = self._open_current(directory)
            try:
                starting_size = os.fstat(fd).st_size
                if starting_size + len(line) > self._max_bytes:
                    self._check_archive(directory)
                    if directory is None:
                        # Windows cannot replace a file with our writer handle open.
                        os.close(fd)
                        fd = -1
                        os.replace(self._path, self._archive)
                    else:
                        os.replace(
                            self._path.name, self._archive.name,
                            src_dir_fd=directory, dst_dir_fd=directory,
                        )
                        os.close(fd)
                        fd = -1
                    fd = self._open_current(directory)
                    starting_size = 0
                remaining = memoryview(line)
                try:
                    while remaining:
                        n = os.write(fd, remaining)
                        if n <= 0:
                            raise OSError("telemetry append made no progress")
                        remaining = remaining[n:]
                except OSError:
                    # Best effort: avoid a partial line after a short append.
                    if len(remaining) != len(line):
                        try:
                            os.ftruncate(fd, starting_size)
                        except OSError:
                            pass
                    raise
            finally:
                if fd != -1:
                    os.close(fd)


class TelemetryStore:
    """Thread-safe in-memory trace ring and optional bounded audit file.

    Reads return detached copies, and sequence numbers increase within this
    store. A later write failure in the optional sink does not fail inference:
    the event stays available in memory and `dropped_file_records` increases.
    An unsafe or unwritable file at initialization fails explicitly.
    """

    def __init__(
        self,
        capacity: int = 512,
        log_path: str | os.PathLike | None = None,
        max_log_bytes: int = 4 * 1024 * 1024,
    ):
        capacity = _integer(capacity, "capacity", minimum=1, maximum=_MAX_CAPACITY)
        max_log_bytes = _integer(max_log_bytes, "file size limit", minimum=1024, maximum=256 * 1024 * 1024)
        self._events: deque[dict] = deque(maxlen=capacity)
        self._condition = threading.Condition()
        self._latest = 0
        self._dropped_file_records = 0
        self._sink = None if log_path is None else _JsonlSink(log_path, max_log_bytes)

    @property
    def latest_seq(self) -> int:
        with self._condition:
            return self._latest

    @property
    def oldest_seq(self) -> int | None:
        with self._condition:
            return self._events[0]["seq"] if self._events else None

    @property
    def disk_enabled(self) -> bool:
        """Whether an audit sink was configured; disclose no destination."""
        return self._sink is not None

    @property
    def dropped_file_records(self) -> int:
        with self._condition:
            return self._dropped_file_records

    def record(
        self,
        *,
        category: str,
        status: str,
        request_uuid: str | uuid.UUID | None = None,
        spans: Sequence[Mapping] = (),
        metrics: Mapping | None = None,
        trigger: Mapping | None = None,
        kind: str = "inference",
    ) -> dict:
        """Validate one event, store it and wake cursor readers."""
        row = {
            "request_uuid": _request_uuid(request_uuid),
            "category": _choice(category, _CATEGORIES, "category"),
            "status": _choice(status, _STATUSES, "status"),
            "kind": _choice(kind, _KINDS, "kind"),
            "spans": _spans(spans),
            "metrics": _metrics(metrics),
            "trigger": _trigger(trigger),
        }
        with self._condition:
            seq = _integer(self._latest + 1, "sequence", minimum=1)
            timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            event = {"seq": seq, "timestamp": timestamp, **row}
            if self._sink is not None:
                try:
                    self._sink.append(_json_line(event).encode("utf-8"))
                except OSError:
                    self._dropped_file_records += 1
            self._events.append(event)
            self._latest = seq
            self._condition.notify_all()
        return copy.deepcopy(event)

    @staticmethod
    def _page(after: int, limit: int | None) -> tuple[int, int]:
        after = _integer(after, "cursor")
        return after, _MAX_CAPACITY if limit is None else _integer(
            limit, "page limit", minimum=1, maximum=_MAX_CAPACITY,
        )

    def _snapshot(self, after: int, limit: int) -> list[dict]:
        result = []
        for event in self._events:
            if event["seq"] > after:
                result.append(event)
                if len(result) == limit:
                    break
        return result

    def events_after(self, after: int = 0, limit: int | None = None) -> list[dict]:
        """Return the earliest retained page after a cursor, in sequence order."""
        after, limit = self._page(after, limit)
        with self._condition:
            retained = self._snapshot(after, limit)
        return copy.deepcopy(retained)

    def wait_after(self, after: int, timeout: int | float = 15, limit: int | None = None) -> list[dict]:
        """Wait for a newer record, returning [] on timeout (seconds)."""
        after, limit = self._page(after, limit)
        timeout = _number(timeout, "wait timeout")
        if timeout > 300:
            raise TelemetryValidationError("telemetry wait timeout exceeds 300 seconds")
        with self._condition:
            self._condition.wait_for(lambda: self._latest > after, timeout)
            retained = self._snapshot(after, limit)
        return copy.deepcopy(retained)

    def export_jsonl(self) -> str:
        """Encode a bounded snapshot of the safe in-memory event schema."""
        with self._condition:
            retained = list(self._events)
        return "".join(_json_line(event) for event in retained)
