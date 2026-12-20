"""Loopback-only HTTP/SSE server for BasisShield Command Center."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import threading
import time
from urllib.parse import parse_qs, unquote, urlsplit
from uuid import UUID, uuid4

from shieldtorch.runtime_policy import RuntimePolicyStore
from shieldtorch.telemetry import TelemetryStore

_HOST = "127.0.0.1"
_DEFAULT_PORT = 8765
_MAX_BODY = 48 * 1024
_MAX_TEXT = 8192
_MAX_GENERATION = 128
_MAX_STATIC = 4 * 1024 * 1024
_REPLAY_LIMIT = 128
_REPLAY_TTL = 30 * 60
_SSE_LIMIT = 4
_SSE_LIFETIME = 28.0
_SSE_HEARTBEAT = 5.0
_HTTP_TIMEOUT = 10.0
_HTTP_SLOTS = 32
_UI_EVENT_LIMIT = 128
_ROLES = frozenset({"SYSTEM_TRUSTED", "USER_UNTRUSTED"})
_CHECK_STAGES = ("manifest", "roles", "determinism")
_CHECK_STATUSES = frozenset({"waiting", "running", "passed", "failed", "skipped"})
_ASSET_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z", re.ASCII)
_DECIMAL = re.compile(r"[0-9]+\Z", re.ASCII)
_MEDIA = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ico": "image/x-icon",
    ".png": "image/png",
}
_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; "
    "font-src 'self'; img-src 'self' data:; connect-src 'self'; "
    "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)


class _APIError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class _Prompt:
    text: str
    role: str
    max_new_tokens: int

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "role": self.role,
            "max_new_tokens": self.max_new_tokens,
        }


def _bad(message: str) -> _APIError:
    return _APIError(HTTPStatus.BAD_REQUEST, "INVALID_REQUEST", message)


def _require_fields(data: dict, allowed: set[str], required: set[str] = frozenset()) -> None:
    if data.keys() - allowed or required - data.keys():
        raise _bad("The request has missing or unsupported fields.")


def _make_prompt(text: object, role: object, budget: object) -> _Prompt:
    if type(text) is not str or not text.strip() or len(text) > _MAX_TEXT:
        raise _bad(f"Text must contain between 1 and {_MAX_TEXT} characters.")
    if type(role) is not str or role not in _ROLES:
        raise _bad("Choose USER_UNTRUSTED or SYSTEM_TRUSTED.")
    if type(budget) is not int or not 1 <= budget <= _MAX_GENERATION:
        raise _bad(f"max_new_tokens must be an integer from 1 to {_MAX_GENERATION}.")
    return _Prompt(text, role, budget)


def _uuid(value: object) -> str:
    if type(value) is not str or len(value) != 36:
        raise _bad("request_uuid must be a canonical UUID.")
    try:
        parsed = UUID(value)
    except ValueError as exc:
        raise _bad("request_uuid must be a canonical UUID.") from exc
    if str(parsed) != value:
        raise _bad("request_uuid must be a canonical UUID.")
    return value


class CommandCenter:
    """Process-scoped operator state; only the trace store is durable."""

    def __init__(
        self,
        backend,
        store: TelemetryStore,
        policy_store: RuntimePolicyStore | None = None,
        *,
        enable_replay: bool = True,
    ) -> None:
        self.backend = backend
        self.store = store
        self.policy_store = RuntimePolicyStore() if policy_store is None else policy_store
        self.csrf_token = secrets.token_urlsafe(32)
        self._execute = threading.Lock()
        self._memory = threading.Lock()
        self._replay_limit = _REPLAY_LIMIT if enable_replay else 0
        self._replay: OrderedDict[str, tuple[float, _Prompt]] = OrderedDict()
        self._self_check: dict = {"run_id": None, "status": "idle", "stages": []}

    def _expire_replay_locked(self) -> None:
        cutoff = time.monotonic() - _REPLAY_TTL
        while self._replay:
            first = next(iter(self._replay.values()))
            if first[0] >= cutoff and len(self._replay) <= self._replay_limit:
                break
            self._replay.popitem(last=False)

    def state(self) -> dict:
        with self._memory:
            self._expire_replay_locked()
            replayable = list(self._replay)
        events = self.store.events_after()[-_UI_EVENT_LIMIT:]
        return {
            "csrf_token": self.csrf_token,
            "backend": self.backend.state(),
            "policy": self.policy_store.snapshot().to_dict(),
            "telemetry": {
                "disk_enabled": self.store.disk_enabled,
                "dropped_file_records": self.store.dropped_file_records,
            },
            "events": events,
            # Use the cursor of this atomic ring snapshot, not a separately
            # read latest counter that might skip an event on SSE connect.
            "latest_seq": events[-1]["seq"] if events else 0,
            "replayable": replayable,
            "replay_enabled": bool(self._replay_limit),
            "self_check": self.self_check_state(),
        }

    def _run_prompt(self, prompt: _Prompt) -> dict:
        if not self._execute.acquire(blocking=False):
            raise _APIError(HTTPStatus.CONFLICT, "ENGINE_BUSY", "The engine is busy. Try again shortly.")
        try:
            result = self.backend.infer(
                prompt.text, prompt.role, self.policy_store.snapshot(), max_new_tokens=prompt.max_new_tokens,
            )
            request_uuid = _uuid(result.get("request_uuid"))
            if self._replay_limit:
                with self._memory:
                    self._replay[request_uuid] = (time.monotonic(), prompt)
                    self._expire_replay_locked()
            return result
        finally:
            self._execute.release()

    def infer(self, data: dict) -> dict:
        _require_fields(data, {"text", "role", "max_new_tokens"}, {"text", "role"})
        return self._run_prompt(_make_prompt(data["text"], data["role"], data.get("max_new_tokens", 16)))

    def replay(self, data: dict) -> dict:
        allowed = {"request_uuid", "text", "role", "max_new_tokens", "mode"}
        _require_fields(data, allowed, {"request_uuid"})
        request_uuid = _uuid(data["request_uuid"])
        mode = data.get("mode", "run")
        if type(mode) is not str or mode not in {"run", "draft"}:
            raise _bad("Replay mode must be run or draft.")
        if mode == "draft" and data.keys() - {"request_uuid", "mode"}:
            raise _bad("Draft replay cannot include edited fields.")
        with self._memory:
            self._expire_replay_locked()
            saved = self._replay.get(request_uuid)
        if saved is None:
            raise _APIError(HTTPStatus.NOT_FOUND, "REPLAY_UNAVAILABLE", "This prompt is no longer in memory.")
        _, previous = saved
        if mode == "draft":
            # Never include this operator-only draft in a trace or read-only API.
            return {"request_uuid": request_uuid, **previous.to_dict()}
        prompt = _make_prompt(
            data.get("text", previous.text),
            data.get("role", previous.role),
            data.get("max_new_tokens", previous.max_new_tokens),
        )
        return self._run_prompt(prompt)

    def update_policy(self, data: dict) -> dict:
        _require_fields(data, {"role_policy", "alarm"})
        if not data:
            raise _bad("Supply a policy field to update.")
        try:
            return self.policy_store.update(**data).to_dict()
        except (TypeError, ValueError, KeyError) as exc:
            raise _bad("Use a role_policy of reject or strip and a boolean alarm value.") from exc

    def self_check_state(self) -> dict:
        with self._memory:
            return {**self._self_check, "stages": [dict(row) for row in self._self_check["stages"]]}

    def start_self_check(self) -> dict:
        if not self._execute.acquire(blocking=False):
            raise _APIError(HTTPStatus.CONFLICT, "ENGINE_BUSY", "The engine is busy. Try again shortly.")
        with self._memory:
            self._self_check = {
                "run_id": str(uuid4()),
                "status": "running",
                "stages": [{"name": name, "status": "waiting"} for name in _CHECK_STAGES],
            }
            run_id = self._self_check["run_id"]

        def progress(stage: str, status: str) -> None:
            if stage not in _CHECK_STAGES or status not in _CHECK_STATUSES:
                return
            with self._memory:
                if self._self_check["run_id"] == run_id:
                    self._self_check["stages"][_CHECK_STAGES.index(stage)]["status"] = status

        def run() -> None:
            try:
                result = self.backend.self_check(self.policy_store.snapshot(), progress=progress)
                status = result.get("status")
                if status not in {"passed", "failed"}:
                    raise RuntimeError("Unknown self-check result")
                with self._memory:
                    # Only allow stage/status fields into public progress state:
                    # backend exception messages may contain operator file paths.
                    for row in result.get("stages", ()):
                        name, row_status = row.get("name"), row.get("status")
                        if name in _CHECK_STAGES and row_status in _CHECK_STATUSES:
                            self._self_check["stages"][_CHECK_STAGES.index(name)]["status"] = row_status
                    self._self_check["status"] = status
                    if type(result.get("request_uuid")) is str:
                        self._self_check["request_uuid"] = _uuid(result["request_uuid"])
            except Exception:
                with self._memory:
                    self._self_check["status"] = "failed"
                    for row in self._self_check["stages"]:
                        if row["status"] == "running":
                            row["status"] = "failed"
                        elif row["status"] == "waiting":
                            row["status"] = "skipped"
            finally:
                self._execute.release()

        try:
            threading.Thread(target=run, daemon=True, name="command-self-check").start()
        except RuntimeError:
            self._execute.release()
            with self._memory:
                self._self_check["status"] = "failed"
            raise
        return self.self_check_state()


class CommandCenterServer(ThreadingHTTPServer):
    """Serve on 127.0.0.1 only; there is deliberately no public bind option."""

    daemon_threads = True
    block_on_close = False

    def __init__(self, app: CommandCenter, port: int = _DEFAULT_PORT, *, static_root: Path | None = None) -> None:
        if type(port) is not int or not 0 <= port <= 65535:
            raise ValueError("Port must be an integer from 0 to 65535.")
        self.app = app
        self.static_root = (Path(__file__).with_name("static") if static_root is None else Path(static_root)).resolve()
        self.sse_slots = threading.BoundedSemaphore(_SSE_LIMIT)
        self._client_slots = threading.BoundedSemaphore(_HTTP_SLOTS)
        self.closing = threading.Event()
        super().__init__((_HOST, port), _Handler)
        port = self.server_address[1]
        suffix = "" if port == 80 else f":{port}"
        self.allowed_hosts = frozenset({f"127.0.0.1{suffix}", f"localhost{suffix}"})

    def process_request(self, request, client_address) -> None:
        if not self._client_slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._client_slots.release()
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._client_slots.release()

    def server_close(self) -> None:
        self.closing.set()
        super().server_close()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "BasisShield"
    sys_version = ""
    server: CommandCenterServer

    def setup(self) -> None:
        self.request.settimeout(_HTTP_TIMEOUT)
        super().setup()

    def log_message(self, _format: str, *args: object) -> None:
        # Keep prompts, query strings, and client-supplied values out of logs.
        pass

    def _headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", _CSP)
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Connection", "close")
        self.close_connection = True

    def _respond(self, status: int, data: bytes, content_type: str, *, attachment: bool = False) -> None:
        self.send_response(status)
        self._headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if attachment:
            self.send_header("Content-Disposition", 'attachment; filename="telemetry.jsonl"')
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("ascii")
        self._respond(status, data, "application/json; charset=utf-8")

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        # BaseHTTP's default HTML could expose a protocol/request value.
        try:
            message = HTTPStatus(code).phrase
        except ValueError:
            message = "Request failed"
        self._json(code, {"code": "HTTP_ERROR", "error": message})

    def _authorize(self, *, write: bool) -> None:
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or hosts[0].lower() not in self.server.allowed_hosts:
            raise _APIError(HTTPStatus.FORBIDDEN, "HOST_FORBIDDEN", "Use the printed local dashboard URL.")
        origins = self.headers.get_all("Origin", [])
        expected_origin = f"http://{hosts[0].lower()}"
        if len(origins) > 1 or (origins and origins[0] != expected_origin):
            raise _APIError(HTTPStatus.FORBIDDEN, "ORIGIN_FORBIDDEN", "Cross-origin access is not allowed.")
        if self.headers.get("Sec-Fetch-Site") == "cross-site":
            raise _APIError(HTTPStatus.FORBIDDEN, "ORIGIN_FORBIDDEN", "Cross-origin access is not allowed.")
        if write:
            tokens = self.headers.get_all("X-Command-Center-Token", [])
            # Explicit same-origin protection for mutations and private replay.
            if not origins or len(tokens) != 1 or not hmac.compare_digest(
                tokens[0].encode("latin-1"), self.server.app.csrf_token.encode("ascii"),
            ):
                raise _APIError(HTTPStatus.FORBIDDEN, "TOKEN_REQUIRED", "Refresh the dashboard and try again.")

    def _read_json(self) -> dict:
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get_all("Transfer-Encoding") or len(lengths) != 1:
            raise _bad("A single Content-Length is required for JSON requests.")
        length = lengths[0]
        if len(length) > 10 or _DECIMAL.fullmatch(length) is None:
            raise _bad("Invalid Content-Length.")
        nbytes = int(length)
        if nbytes > _MAX_BODY:
            raise _APIError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "BODY_TOO_LARGE", "The JSON request is too large.")
        types = self.headers.get_all("Content-Type", [])
        if len(types) != 1 or types[0].split(";", 1)[0].strip().lower() != "application/json":
            raise _APIError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "JSON_REQUIRED", "Use application/json.")

        def object_pairs(items: list[tuple[str, object]]) -> dict:
            result = {}
            for name, value in items:
                if name in result:
                    raise ValueError("duplicate key")
                result[name] = value
            return result

        def reject_constant(_value: str) -> object:
            raise ValueError("nonfinite JSON value")

        try:
            data = self.rfile.read(nbytes)
            if len(data) != nbytes:
                raise ValueError("truncated body")
            decoded = json.loads(data.decode("utf-8"), object_pairs_hook=object_pairs, parse_constant=reject_constant)
        except (UnicodeError, ValueError, RecursionError) as exc:
            raise _bad("The request body must be valid JSON with unique keys.") from exc
        if type(decoded) is not dict:
            raise _bad("The request body must be a JSON object.")
        return decoded

    def _static(self, path: str) -> None:
        if path == "/":
            parts = ("index.html",)
        elif path == "/favicon.ico":
            parts = ("favicon.ico",)
        elif path == "/favicon.svg":
            parts = ("favicon.svg",)
        elif path.startswith("/static/"):
            parts = tuple(unquote(path[len("/static/"):]).split("/"))
        else:
            raise _APIError(HTTPStatus.NOT_FOUND, "NOT_FOUND", "Route not found.")
        if not parts or len(parts) > 4 or any(_ASSET_NAME.fullmatch(part) is None for part in parts):
            raise _APIError(HTTPStatus.NOT_FOUND, "NOT_FOUND", "Asset not found.")
        media = _MEDIA.get(Path(parts[-1]).suffix.lower())
        try:
            target = self.server.static_root.joinpath(*parts).resolve(strict=True)
            if media is None or not target.is_relative_to(self.server.static_root) or not target.is_file():
                raise FileNotFoundError
            with target.open("rb") as stream:
                data = stream.read(_MAX_STATIC + 1)
            if len(data) > _MAX_STATIC:
                raise FileNotFoundError
        except (OSError, ValueError, RuntimeError) as exc:
            raise _APIError(HTTPStatus.NOT_FOUND, "NOT_FOUND", "Asset not found.") from exc
        self._respond(HTTPStatus.OK, data, media)

    def _events(self, query: str) -> None:
        try:
            args = parse_qs(query, keep_blank_values=True, max_num_fields=4)
        except ValueError as exc:
            raise _bad("Invalid event cursor.") from exc
        last_event_ids = self.headers.get_all("Last-Event-ID", [])
        if args.keys() - {"after"} or len(args.get("after", [])) > 1 or len(last_event_ids) > 1:
            raise _bad("Invalid event cursor.")
        cursor_text = last_event_ids[0] if last_event_ids else args.get("after", ["0"])[0]
        if len(cursor_text) > 19 or _DECIMAL.fullmatch(cursor_text) is None:
            raise _bad("Invalid event cursor.")
        cursor = int(cursor_text)
        store = self.server.app.store
        if cursor > store.latest_seq:
            cursor = 0  # Last-Event-ID may come from a prior server process.
        if not self.server.sse_slots.acquire(blocking=False):
            raise _APIError(HTTPStatus.SERVICE_UNAVAILABLE, "STREAM_BUSY", "Too many open event streams.")
        try:
            self.send_response(HTTPStatus.OK)
            self._headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self.wfile.write(b"retry: 1500\n: connected\n\n")
            self.wfile.flush()
            deadline = time.monotonic() + _SSE_LIFETIME
            while not self.server.closing.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                events = store.wait_after(cursor, timeout=min(remaining, _SSE_HEARTBEAT), limit=64)
                if self.server.closing.is_set():
                    break
                if not events:
                    self.wfile.write(b": heartbeat\n\n")
                for event in events:
                    cursor = event["seq"]
                    body = json.dumps(event, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
                    self.wfile.write(f"id: {cursor}\nevent: trace\ndata: {body}\n\n".encode("ascii"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        finally:
            self.server.sse_slots.release()

    def _handle(self, method: str) -> None:
        try:
            if not self.path.startswith("/") or self.path.startswith("//"):
                raise _bad("Invalid request target.")
            url = urlsplit(self.path)
            if url.scheme or url.netloc or url.fragment:
                raise _bad("Invalid request target.")
            path = url.path
            self._authorize(write=method not in {"GET", "HEAD"})
            app = self.server.app
            if method == "GET" and path == "/api/events":
                self._events(url.query)
                return
            if url.query and path.startswith("/api/"):
                raise _bad("This endpoint does not accept query fields.")
            if method in {"GET", "HEAD"} and not path.startswith("/api/"):
                self._static(path)
            elif method == "GET" and path == "/api/state":
                self._json(HTTPStatus.OK, app.state())
            elif method == "GET" and path == "/api/self-check":
                self._json(HTTPStatus.OK, app.self_check_state())
            elif method == "GET" and path == "/api/export":
                payload = app.store.export_jsonl().encode("utf-8")
                self._respond(HTTPStatus.OK, payload, "application/x-ndjson; charset=utf-8", attachment=True)
            elif method == "POST" and path == "/api/infer":
                self._json(HTTPStatus.OK, app.infer(self._read_json()))
            elif method == "POST" and path == "/api/replay":
                self._json(HTTPStatus.OK, app.replay(self._read_json()))
            elif method == "POST" and path == "/api/self-check":
                _require_fields(self._read_json(), set())
                self._json(HTTPStatus.ACCEPTED, app.start_self_check())
            elif method == "PATCH" and path == "/api/policy":
                self._json(HTTPStatus.OK, {"policy": app.update_policy(self._read_json())})
            else:
                raise _APIError(HTTPStatus.NOT_FOUND, "NOT_FOUND", "Route not found.")
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True
        except _APIError as exc:
            self._json(exc.status, {"code": exc.code, "error": exc.message})
        except Exception:
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"code": "SERVER_ERROR", "error": "Internal dashboard error."})

    def do_GET(self) -> None:
        self._handle("GET")

    def do_HEAD(self) -> None:
        self._handle("HEAD")

    def do_POST(self) -> None:
        self._handle("POST")

    def do_PATCH(self) -> None:
        self._handle("PATCH")

    def do_OPTIONS(self) -> None:
        self._handle("OPTIONS")


def _uint64(value: str) -> int:
    try:
        seed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an unsigned 64-bit integer") from exc
    if not 0 <= seed < 2**64:
        raise argparse.ArgumentTypeError("expected an unsigned 64-bit integer")
    return seed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="use explicit demo metrics (default)")
    mode.add_argument("--native", action="store_true", help="load a verified local Qwen2 bundle")
    parser.add_argument("--port", type=int, default=_DEFAULT_PORT, help="loopback port (default: %(default)s)")
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--trusted-manifest", type=Path)
    parser.add_argument("--tokenizer", type=Path, help="operator-trusted local tokenizer JSON")
    parser.add_argument("--role-template", type=Path, help="operator-trusted token-role template JSON")
    parser.add_argument("--key-file", type=Path, help="operator-owned private raw key file for a keyed bundle")
    parser.add_argument("--prefill-seed", type=_uint64)
    parser.add_argument("--device", default=None, help="device for native mode (cpu, cuda:0, etc.)")
    parser.add_argument("--log-file", type=Path, default=Path("logs") / "telemetry.jsonl")
    parser.add_argument("--no-log", action="store_true", help="use in-memory traces only")
    parser.add_argument("--no-replay", action="store_true", help="do not retain prompt text even in process memory")
    args = parser.parse_args(argv)
    paths = (args.bundle, args.trusted_manifest, args.tokenizer, args.role_template)
    if args.native and any(path is None for path in paths):
        parser.error("--native requires --bundle, --trusted-manifest, --tokenizer and --role-template")
    if not args.native and any(value is not None for value in (*paths, args.key_file, args.prefill_seed, args.device)):
        parser.error("bundle, key, device and seed options require --native")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")

    from .backend import DemoBackend, NativeBackend

    try:
        store = TelemetryStore(log_path=None if args.no_log else args.log_file)
        if args.native:
            backend = NativeBackend(
                store, *paths, device=args.device or "cpu", key_file=args.key_file, prefill_seed=args.prefill_seed,
            )
        else:
            backend = DemoBackend(store)
        app = CommandCenter(backend, store, enable_replay=not args.no_replay)
        with CommandCenterServer(app, args.port) as httpd:
            print(f"BasisShield Command Center: http://{_HOST}:{httpd.server_port}", flush=True)
            try:
                httpd.serve_forever()
            except KeyboardInterrupt:
                pass
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
