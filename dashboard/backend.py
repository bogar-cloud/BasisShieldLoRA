"""Loopback dashboard inference. Request bodies are never sent to telemetry."""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock, Thread
from time import perf_counter
from typing import Callable

from shieldtorch.runtime_policy import (
    RoleGuardViolation,
    RuntimePolicy,
    assemble_role_token_ids,
    guard_role_text,
)
from shieldtorch.telemetry import TelemetryStore

_SYSTEM = "You are a concise, helpful assistant."
_OPERATOR_USER = "Please respond with a short greeting."
_SELF_CHECK_USER = "Please say OK."
_MAX_CHARS = 8192
_MAX_CONTEXT = 2048
_MAX_GENERATION = 128
_MAX_TOKENIZER_BYTES = 32 * 1024 * 1024
_MIB = 1024 * 1024
_ROLES = frozenset(("USER_UNTRUSTED", "SYSTEM_TRUSTED"))
_CUDA = re.compile(r"cuda:(0|[1-9][0-9]{0,2})\Z")
_Progress = Callable[[str, str], None]


class BackendConfigurationError(ValueError):
    """Invalid operator-provided configuration; message is safe for the CLI."""


def _milliseconds(start: float, end: float | None = None) -> float:
    return max(0.0, ((perf_counter() if end is None else end) - start) * 1000.0)


def _span(name: str, origin: float, start: float, end: float | None = None) -> dict:
    return {"name": name, "start_ms": _milliseconds(origin, start), "duration_ms": _milliseconds(start, end)}


def _request_parts(text: str, role: str, policy: RuntimePolicy, max_new_tokens: int) -> tuple[str, str]:
    if type(role) is not str or role not in _ROLES:
        raise ValueError("unrecognized role")
    if type(text) is not str or not text.strip() or len(text) > _MAX_CHARS:
        raise ValueError(f"text must contain 1–{_MAX_CHARS} characters")
    if type(policy) is not RuntimePolicy:
        raise TypeError("expected an immutable RuntimePolicy")
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= _MAX_GENERATION:
        raise ValueError(f"max_new_tokens must be in [1,{_MAX_GENERATION}]")
    # Role labels exist only on the local operator endpoint. A system edit
    # is a separate trusted payload, never inferred from user markup.
    return (text, _OPERATOR_USER) if role == "SYSTEM_TRUSTED" else (_SYSTEM, text)


def _hardware(source: str = "unavailable") -> dict:
    return {"source": source, "arena_mib": None, "kv_cache_mib": None,
            "used_vram_mib": None, "free_vram_mib": None, "total_vram_mib": None,
            "peak_vram_mib": None, "estimated": True}


def _bounded_read(path: str | Path, limit: int) -> bytes:
    with Path(path).open("rb") as stream:
        data = stream.read(limit + 1)
    if not data or len(data) > limit:
        raise ValueError("invalid input file size")
    return data


def _trusted_tokenizer(path: str | Path):
    try:
        from tokenizers import Tokenizer
    except ImportError:
        raise BackendConfigurationError("Native dashboard mode requires tokenizers>=0.21,<1.") from None
    if not all(hasattr(Tokenizer, name) for name in ("encode", "decode", "get_vocab", "token_to_id")):
        raise BackendConfigurationError("Native dashboard mode requires the classic tokenizers API (>=0.21,<1).")
    payload = _bounded_read(path, _MAX_TOKENIZER_BYTES).decode("utf-8")
    metadata = json.loads(payload)
    if type(metadata) is not dict:
        raise ValueError("tokenizer JSON must be an object")
    added = metadata.get("added_tokens", [])
    if type(added) is not list:
        raise ValueError("added_tokens must be an array")
    tokenizer = Tokenizer.from_str(payload)
    # The dashboard enforces the request budget itself. Do not silently drop
    # or pad tokens before the two independently guarded fields are composed.
    tokenizer.no_truncation()
    tokenizer.no_padding()
    specials = set()
    for entry in added:
        if type(entry) is not dict:
            raise ValueError("added token must be an object")
        if entry.get("special") is True:
            token_id = entry.get("id")
            content = entry.get("content")
            if (
                type(token_id) is not int or token_id < 0 or type(content) is not str
                or tokenizer.token_to_id(content) != token_id
            ):
                raise ValueError("invalid trusted special token ID")
            specials.add(token_id)
    return tokenizer, frozenset(specials)


@dataclass
class _MemorySample:
    free_bytes: int
    total_bytes: int

    @property
    def used_mib(self) -> float:
        return (self.total_bytes - self.free_bytes) / _MIB


class _GpuMeter:
    """Optional sampled whole-device accounting, not allocator accounting."""

    def __init__(self, device: str) -> None:
        match = _CUDA.fullmatch(device)
        self._query = None
        self._device = int(match[1]) if match is not None else -1
        if match is not None:
            try:
                from shieldtorch import _core

                self._query = getattr(_core, "cuda_memory_info", None)
            except ImportError:
                pass

    def snapshot(self) -> _MemorySample | None:
        if self._query is None:
            return None
        try:
            result = self._query(self._device)
            if result is None:
                return None
            free, total = result
            free, total = int(free), int(total)
            if 0 <= free <= total and total > 0:
                return _MemorySample(free, total)
        except (RuntimeError, ValueError, TypeError, OSError):
            pass
        return None

    def profile(self) -> _Sampler:
        return _Sampler(self)


class _Sampler:
    def __init__(self, meter: _GpuMeter) -> None:
        self.meter = meter
        self.stop = Event()
        self.thread = None
        self.latest: _MemorySample | None = None
        self.peak: float | None = None

    def _sample(self) -> None:
        sample = self.meter.snapshot()
        if sample is not None:
            self.latest = sample
            self.peak = sample.used_mib if self.peak is None else max(self.peak, sample.used_mib)

    def _run(self) -> None:
        while not self.stop.wait(0.05):
            self._sample()

    def __enter__(self) -> _Sampler:
        if self.meter._query is not None:
            self._sample()
            self.thread = Thread(target=self._run, name="shieldtorch-vram-sampler", daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
            self._sample()


class _Backend:
    def __init__(self, store: TelemetryStore) -> None:
        self._telemetry = store
        self._state_lock = Lock()
        self._execution = Lock()
        self._state: dict = {}
        self._latest_check = None

    def state(self) -> dict:
        with self._state_lock:
            return deepcopy({**self._state, "self_check": self._latest_check})

    def _update_state(self, **values: object) -> None:
        with self._state_lock:
            self._state.update(values)

    def _record(
        self, *, category="PASSED", status="passed", spans=(), metrics=None, trigger=None,
        output: str | None = None, kind="inference",
    ) -> dict:
        event = self._telemetry.record(
            category=category, status=status, spans=spans, metrics=metrics, trigger=trigger, kind=kind,
        )
        return {**event, "output": output} if kind == "inference" else event

    def _finish_check(self, stage_results: list, category: str, start: float, spans=()) -> dict:
        status = "passed" if category == "PASSED" else "failed"
        event = self._record(
            kind="self_check", category=category, status="passed" if status == "passed" else
            ("blocked" if category in ("MANIFEST_MISMATCH", "ROLE_BOUNDARY_VIOLATION", "CONTROL_TOKEN_SPOOF") else "error"),
            spans=spans,
            metrics={
                "total_ms": _milliseconds(start),
                **{f"{stage['name']}_ms": stage["duration_ms"] for stage in spans
                   if stage["name"] in ("manifest_check", "role_guard")},
            },
        )
        with self._state_lock:
            result = {"mode": self._state["mode"], "status": status, "stages": stage_results,
                      "request_uuid": event["request_uuid"]}
            self._latest_check = deepcopy(result)
        return result

    @staticmethod
    def _progress(callback: _Progress | None, name: str, status: str) -> None:
        if callback is not None:
            callback(name, status)


def _stage(name: str, status: str, message: str) -> dict:
    return {"name": name, "status": status, "message": message}


class DemoBackend(_Backend):
    """Dependency-free dashboard demonstration: no model or integrity pass asserted."""

    def __init__(self, store: TelemetryStore) -> None:
        super().__init__(store)
        self._state = {
            "mode": "demo", "device": "demo", "ready": True, "integrity": "demo",
            "manifest_sha256": None, "layouts": {"vocab": False, "prefill": False},
            "hardware": {
                **_hardware("demo"), "arena_mib": 2944, "kv_cache_mib": 96,
                "used_vram_mib": 3776, "free_vram_mib": 2368, "total_vram_mib": 6144,
                "peak_vram_mib": 3904,
            },
        }

    def infer(self, text: str, role: str, policy: RuntimePolicy, *, max_new_tokens: int = 16) -> dict:
        system, user = _request_parts(text, role, policy, max_new_tokens)
        start = perf_counter()
        try:
            guard_role_text(system, user)
        except RoleGuardViolation as issue:
            elapsed = _milliseconds(start)
            return self._record(
                category=issue.category, status="blocked", trigger=issue.trigger,
                spans=[{"name": "role_guard", "start_ms": 0.0, "duration_ms": elapsed}],
                metrics={"role_guard_ms": elapsed, "total_ms": elapsed},
            )
        # Sample only synthetic fixed values; no ordinary role output echoed.
        role_ms = _milliseconds(start)
        count = min(max_new_tokens, 12)
        input_count = max(1, len(system.split()) + len(user.split()))
        prefill = min(84.0, 29.0 + input_count * 0.7)
        decode = (count - 1) * 15.0
        total = role_ms + prefill + decode
        return self._record(
            spans=[
                {"name": "role_guard", "start_ms": 0.0, "duration_ms": role_ms},
                {"name": "prefill", "start_ms": role_ms, "duration_ms": prefill},
                {"name": "decode", "start_ms": role_ms + prefill, "duration_ms": decode},
            ],
            metrics={
                "total_ms": total, "role_guard_ms": role_ms, "prefill_ms": prefill, "decode_ms": decode,
                "ttft_ms": role_ms + prefill, "input_tokens": input_count, "output_tokens": count,
                "tokens_per_s": count * 1000.0 / (prefill + decode), "peak_vram_mib": 3904,
            },
            output="Demo response · no model is loaded. The chart and hardware sample are simulated.",
        )

    def self_check(self, policy: RuntimePolicy, progress: _Progress | None = None) -> dict:
        if type(policy) is not RuntimePolicy:
            raise TypeError("expected an immutable RuntimePolicy")
        start = perf_counter()
        self._progress(progress, "manifest", "skipped")
        self._progress(progress, "roles", "running")
        try:
            guard_role_text(_SYSTEM, _SELF_CHECK_USER)
            try:
                guard_role_text(_SYSTEM, "[user]")
            except RoleGuardViolation:
                pass
            else:
                raise ValueError("fixed role-tag fixture was not rejected")
        except (RoleGuardViolation, ValueError):
            role_status = "failed"
        else:
            role_status = "passed"
        done = _stage("roles", role_status, "Plain text accepted and the fixed role tag rejected."
                      if role_status == "passed" else "The structural text guard self-check failed.")
        self._progress(progress, "roles", role_status)
        self._progress(progress, "determinism", "skipped")
        return self._finish_check([
            _stage("manifest", "skipped", "Demo mode never verifies a model bundle."),
            done,
            _stage("determinism", "skipped", "Demo mode has no model outputs to compare."),
        ], "PASSED" if role_status == "passed" else "ROLE_BOUNDARY_VIOLATION",
           start, [_span("role_guard", start, start)])


class NativeBackend(_Backend):
    """Operator-selected verified Qwen2 snapshot; serialize use of the native model."""

    def __init__(
        self, store: TelemetryStore,
        bundle: str | Path, trusted_manifest: str | Path,
        tokenizer: str | Path, role_template: str | Path, *,
        device: str = "cpu", key_file: str | Path | None = None, prefill_seed: int | None = None,
    ) -> None:
        super().__init__(store)
        if type(device) is not str or (device != "cpu" and _CUDA.fullmatch(device) is None):
            raise BackendConfigurationError("Device must be cpu or cuda:N.")
        if prefill_seed is not None and (type(prefill_seed) is not int or not 0 <= prefill_seed < 2**64):
            raise BackendConfigurationError("Prefill seed must be an unsigned 64-bit integer.")
        from shieldtorch.bundle import BundleGate
        from shieldtorch.manifest import BundleManifest, MAX_MANIFEST_BYTES

        self._bundle_root = Path(bundle).absolute()
        self._prefill_seed = prefill_seed
        self._meter = _GpuMeter(device)
        self._manifest = None
        self._model = None
        self._template = None
        self._tokenizer = None
        self._state = {
            "mode": "native", "device": device, "ready": False, "integrity": "pending", "manifest_sha256": None,
            "layouts": {"vocab": False, "prefill": prefill_seed is not None}, "hardware": _hardware(),
        }
        start = perf_counter()
        try:
            expected = _bounded_read(trusted_manifest, MAX_MANIFEST_BYTES)
            self._manifest = BundleManifest.from_bytes(expected)
            self._update_state(manifest_sha256=hashlib.sha256(expected).hexdigest())
            gate = BundleGate(self._bundle_root, self._manifest)
            verified = gate.verify()
        except (OSError, ValueError, RuntimeError):
            self._manifest = None
            self._update_state(integrity="mismatch")
            end = perf_counter()
            self._record(category="MANIFEST_MISMATCH", status="blocked", kind="startup",
                         spans=[_span("manifest_check", start, start, end)],
                         metrics={"manifest_check_ms": _milliseconds(start, end), "total_ms": _milliseconds(start, end)})
            return

        verify_end = perf_counter()
        self._update_state(integrity="verified")
        try:
            from shieldtorch.native_model import NativeCausalLM, _parse_config_object, _verified_config_bytes
            from shieldtorch.qwen2_engine import Qwen2CausalLM
            from shieldtorch.run_qwen2 import _load_role_template

            config = _parse_config_object(_verified_config_bytes(verified, "native_config.json"))
            tokenizer_object, special_ids = _trusted_tokenizer(tokenizer)
            template = _load_role_template(Path(role_template))
            if not special_ids.issubset(template.reserved_ids):
                raise BackendConfigurationError("Trusted role template must reserve all tokenizer special IDs.")
            vocab_size = config.get("vocab_size")
            if type(vocab_size) is not int or template.vocab_size != vocab_size:
                raise BackendConfigurationError("Trusted role template vocabulary does not match the model.")
            if any(not 0 <= token_id < vocab_size for token_id in tokenizer_object.get_vocab().values()):
                raise BackendConfigurationError("Trusted tokenizer IDs do not fit the model vocabulary.")
            key = None
            if key_file is not None:
                from shieldtorch.pack_weights import _read_private_key
                key = _read_private_key(key_file)

            def initialize(bundle_handle):
                model = NativeCausalLM.from_pretrained(bundle_handle, key=key, device=device)
                if not isinstance(model, Qwen2CausalLM):
                    raise BackendConfigurationError("Command Center requires a verified Qwen2 bundle.")
                if not set(model.eos_token_ids).issubset(template.reserved_ids):
                    raise BackendConfigurationError("Trusted role template must reserve every model EOS ID.")
                return model

            self._model = gate.initialize(initialize)
            self._tokenizer = tokenizer_object
            self._template = template
        except BackendConfigurationError:
            raise
        except Exception:
            # Native/path/key exceptions can contain local paths or details; the
            # browser and terminal adapter get only this deliberate message.
            raise BackendConfigurationError(
                "Could not load the native Qwen2 runtime. Check the trusted tokenizer/template, device and key."
            ) from None

        arena_mib = sum(
            file.exact_byte_size for file in self._manifest.files if file.path.endswith(".shield")
        ) / _MIB
        hw = _hardware("cuda-estimate" if device != "cpu" else "cpu")
        hw["arena_mib"] = arena_mib
        sample = self._meter.snapshot()
        if sample is not None:
            hw.update(source="cuda-sampled", used_vram_mib=sample.used_mib,
                      total_vram_mib=sample.total_bytes / _MIB, free_vram_mib=sample.free_bytes / _MIB)
        self._update_state(
            ready=True, hardware=hw, layouts={"vocab": config.get("vocab_layout") is not None,
                                               "prefill": prefill_seed is not None},
        )
        self._record(kind="startup", spans=[_span("manifest_check", start, start, verify_end)],
                     metrics={"manifest_check_ms": _milliseconds(start, verify_end), "total_ms": _milliseconds(start)})

    def _guarded_ids(self, context, policy: RuntimePolicy, token_budget: int):
        """Both fields are separately validated and encoded without auto framing."""
        assert self._model is not None and self._tokenizer is not None and self._template is not None
        system_encoded = self._tokenizer.encode(context.system_text, add_special_tokens=False)
        user_encoded = self._tokenizer.encode(context.user_text, add_special_tokens=False)
        budget = min(_MAX_CONTEXT, self._model.max_position_embeddings) - token_budget
        return assemble_role_token_ids(
            context, system_encoded.ids, user_encoded.ids,
            template=self._template, policy=policy, max_tokens=budget,
            system_offsets=system_encoded.offsets, user_offsets=user_encoded.offsets,
        )

    def _generate(self, ids: tuple[int, ...], budget: int):
        assert self._model is not None
        profiler = getattr(self._model, "generate_profiled", None)
        opts = {"max_new_tokens": budget, "prefill_seed": self._prefill_seed}
        if profiler is not None:
            result, profile = profiler(list(ids), **opts)
        else:
            start = perf_counter()
            result, profile = self._model.generate(list(ids), **opts), {"generation_ms": _milliseconds(start)}
        return result[0, len(ids):].tolist(), profile

    def infer(self, text: str, role: str, policy: RuntimePolicy, *, max_new_tokens: int = 16) -> dict:
        system, user = _request_parts(text, role, policy, max_new_tokens)
        start = perf_counter()
        spans: list[dict] = []
        metrics: dict = {}
        with self._execution:
            acquired = perf_counter()
            spans.append(_span("queue", start, start, acquired))
            if not self.state()["ready"] or self._model is None:
                return self._record(category="MANIFEST_MISMATCH", status="blocked", spans=spans,
                                    metrics={"total_ms": _milliseconds(start)})
            try:
                context = guard_role_text(system, user)
                ids, issue = self._guarded_ids(context, policy, max_new_tokens)
            except RoleGuardViolation as issue:
                span = _span("role_guard", start, acquired)
                return self._record(
                    category=issue.category, status="blocked", trigger=issue.trigger, spans=[*spans, span],
                    metrics={"role_guard_ms": span["duration_ms"], "total_ms": _milliseconds(start)},
                )
            except Exception:
                # A codec or another unexpected preparation failure is not
                # evidence of a role-policy decision. Audit without details.
                span = _span("role_guard", start, acquired)
                return self._record(
                    category="INFERENCE_ERROR", status="error", spans=[*spans, span],
                    metrics={"role_guard_ms": span["duration_ms"], "total_ms": _milliseconds(start)},
                )
            spans.append(_span("role_guard", start, acquired))
            metrics["role_guard_ms"] = spans[-1]["duration_ms"]
            metrics["input_tokens"] = len(ids)

            try:
                with self._meter.profile() as sampler:
                    generation_start = perf_counter()
                    tokens, profile = self._generate(ids, max_new_tokens)
                assert self._tokenizer is not None
                output = self._tokenizer.decode(tokens, skip_special_tokens=True)
            except Exception:
                return self._record(category="INFERENCE_ERROR", status="error", spans=spans,
                                    metrics={**metrics, "total_ms": _milliseconds(start)})

            base_ms = _milliseconds(start, generation_start)
            for name in ("prefill", "decode"):
                duration = profile.get(f"{name}_ms")
                offset = profile.get(f"{name}_start_ms")
                metrics[f"{name}_ms"] = duration
                if duration is not None and offset is not None:
                    spans.append({"name": name, "start_ms": base_ms + offset, "duration_ms": duration})
            if profile.get("ttft_ms") is not None:
                metrics["ttft_ms"] = base_ms + profile["ttft_ms"]
            metrics["output_tokens"] = len(tokens)
            duration = profile.get("generation_ms")
            if duration is not None and duration > 0.0:
                metrics["tokens_per_s"] = len(tokens) * 1000.0 / duration
            metrics["peak_vram_mib"] = sampler.peak
            metrics["total_ms"] = _milliseconds(start)
            with self._state_lock:
                hw = self._state["hardware"]
                kv = profile.get("kv_cache_bytes")
                hw["kv_cache_mib"] = kv / _MIB if kv is not None else None
                hw["peak_vram_mib"] = sampler.peak
                if sampler.latest is not None:
                    hw.update(source="cuda-sampled", used_vram_mib=sampler.latest.used_mib,
                              total_vram_mib=sampler.latest.total_bytes / _MIB,
                              free_vram_mib=sampler.latest.free_bytes / _MIB)
            return self._record(
                category=issue.category if issue is not None else "PASSED",
                status="filtered" if issue is not None else "passed",
                trigger=issue.trigger if issue is not None else None,
                spans=spans, metrics=metrics, output=output,
            )

    def self_check(self, policy: RuntimePolicy, progress: _Progress | None = None) -> dict:
        if type(policy) is not RuntimePolicy:
            raise TypeError("expected an immutable RuntimePolicy")
        from shieldtorch.bundle import BundleGate
        from shieldtorch.neurosymbolic import RoleBoundaryError, RoleBoundaryGuard

        start = perf_counter()
        stages: list[dict] = []
        spans: list[dict] = []
        with self._execution:
            self._progress(progress, "manifest", "running")
            verify_start = perf_counter()
            try:
                if self._manifest is None:
                    raise ValueError("no previously parsed trusted manifest")
                BundleGate(self._bundle_root, self._manifest).verify()
            except (OSError, ValueError, RuntimeError):
                self._update_state(integrity="mismatch", ready=False)
                spans.append(_span("manifest_check", start, verify_start))
                stages.extend([
                    _stage("manifest", "failed", "Bundle bytes could not be reverified."),
                    _stage("roles", "skipped", "An integrity check must pass first."),
                    _stage("determinism", "skipped", "An integrity check must pass first."),
                ])
                for row in stages:
                    self._progress(progress, row["name"], row["status"])
                return self._finish_check(stages, "MANIFEST_MISMATCH", start, spans)
            spans.append(_span("manifest_check", start, verify_start))
            stages.append(_stage("manifest", "passed", "Trusted manifest reverified against current bundle bytes."))
            self._progress(progress, "manifest", "passed")
            if not self.state()["ready"]:
                stages.extend([
                    _stage("roles", "skipped", "No ready model; restart after fixing the snapshot."),
                    _stage("determinism", "skipped", "No ready model; restart after fixing the snapshot."),
                ])
                for row in stages[1:]:
                    self._progress(progress, row["name"], row["status"])
                return self._finish_check(stages, "INFERENCE_ERROR", start, spans)

            self._progress(progress, "roles", "running")
            role_start = perf_counter()
            try:
                context = guard_role_text(_SYSTEM, _SELF_CHECK_USER)
                ids, issue = self._guarded_ids(context, policy, 2)
                assert self._template is not None
                if issue is not None:
                    raise ValueError("expected the built-in plain fixture to be accepted")
                # Exercise a single native reserved ID in the built-in user
                # fixture, not an external payload or a model bypass.
                try:
                    RoleBoundaryGuard.build_token_ids(
                        [], [self._template.reserved_ids[0]], template=self._template,
                        policy="reject", max_tokens=_MAX_CONTEXT,
                    )
                except RoleBoundaryError:
                    pass
                else:
                    raise ValueError("native guard accepted the reserved test ID")
            except Exception:
                spans.append(_span("role_guard", start, role_start))
                stages.extend([
                    _stage("roles", "failed", "Built-in role boundary checks did not pass."),
                    _stage("determinism", "skipped", "Role boundary checks must pass first."),
                ])
                self._progress(progress, "roles", "failed")
                self._progress(progress, "determinism", "skipped")
                return self._finish_check(stages, "ROLE_BOUNDARY_VIOLATION", start, spans)
            spans.append(_span("role_guard", start, role_start))
            stages.append(_stage("roles", "passed", "Plain input accepted; reserved test ID rejected."))
            self._progress(progress, "roles", "passed")

            self._progress(progress, "determinism", "running")
            deterministic_start = perf_counter()
            try:
                first, _ = self._generate(ids, 2)
                second, _ = self._generate(ids, 2)
                same = bool(first) and first == second
            except Exception:
                same = False
            spans.append(_span("determinism", start, deterministic_start))
            status = "passed" if same else "failed"
            stages.append(_stage("determinism", status, "Two short greedy runs returned identical token IDs."
                                 if same else "Two short greedy runs did not return matching nonempty IDs."))
            self._progress(progress, "determinism", status)
            return self._finish_check(stages, "PASSED" if same else "INFERENCE_ERROR", start, spans)
