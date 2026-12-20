"""Offline verified inference for a CPU FP32 sequential v2 linear stack.

This reference CLI does not load a transformer, download a model, train, or
execute the experimental benchmark. The deployment supplies its trust key,
private runtime secret, and layer configuration independently of the checkpoint.
Only a signed, verified tensor-only checkpoint can enter the binding phase.
The stack is linear only (no implicit activations or normalization) and uses
the default v2 digest epsilon; artifact/config version 1 fixes these choices.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import stat
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor, nn

from .inference_state import InferenceContext, SnapshotStore
from .release_artifact import (
    MAX_MANIFEST_BYTES,
    ArtifactError,
    ArtifactLoad,
    ReadyRelease,
    ReleaseManifest,
)
from .shield_v2 import BasisShieldLoRAV2, BasisShieldV2Key

MAX_CHECKPOINT_BYTES = 64 * 1024 * 1024
MAX_JSON_BYTES = 1024 * 1024
MAX_SECRET_BYTES = 4096
MAX_ROWS = 128
MAX_WIDTH = 2048
MAX_LAYERS = 32
MAX_RANK = 64
MAX_POOL = 256
MAX_TENSOR_VALUES = 8 * 1024 * 1024


class InferenceCLIError(ValueError):
    """Invalid release configuration, checkpoint or request input."""


def _read_local(path: Path, label: str, limit: int, *, private: bool = False) -> bytes:
    if private and (not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "geteuid")):
        raise InferenceCLIError("private runtime-file validation requires a POSIX host")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    if private:
        flags |= os.O_NOFOLLOW
    try:
        with os.fdopen(os.open(path, flags), "rb") as source:
            mode = os.fstat(source.fileno())
            if not stat.S_ISREG(mode.st_mode):
                raise InferenceCLIError(f"{label} must be a regular file")
            if private and (mode.st_uid != os.geteuid() or mode.st_mode & 0o077):
                raise InferenceCLIError(f"{label} must be owned by this user with no group/other access")
            if not 0 < mode.st_size <= limit:
                raise InferenceCLIError(f"{label} must be nonempty and at most {limit} bytes")
            payload = source.read(limit + 1)
    except OSError as exc:
        raise InferenceCLIError(f"unable to read {label}") from exc
    if not 0 < len(payload) <= limit:
        raise InferenceCLIError(f"{label} must be nonempty and at most {limit} bytes")
    return payload


def _json_unique(values: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in values:
        if key in result:
            raise InferenceCLIError("duplicate JSON field")
        result[key] = value
    return result


def _reject_json_constant(_: str) -> object:
    raise InferenceCLIError("nonfinite JSON value")


def _parse_json(payload: bytes, label: str) -> object:
    if type(payload) is not bytes or not 0 < len(payload) <= MAX_JSON_BYTES:
        raise InferenceCLIError(f"{label} must be a bounded, nonempty JSON document")
    try:
        return json.loads(
            payload.decode("utf-8"), object_pairs_hook=_json_unique,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise InferenceCLIError(f"invalid {label} JSON") from exc


def _bounded_int(value: object, name: str, maximum: int) -> int:
    if type(value) is not int or not 1 <= value <= maximum:
        raise InferenceCLIError(f"{name} must be an integer in [1, {maximum}]")
    return value


def _finite_float(value: object, name: str) -> float:
    if type(value) not in (int, float):
        raise InferenceCLIError(f"{name} must be a finite number")
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise InferenceCLIError(f"{name} must be a finite number") from exc
    if not math.isfinite(numeric) or abs(numeric) > torch.finfo(torch.float32).max:
        raise InferenceCLIError(f"{name} must be finite in FP32")
    return numeric


@dataclass(frozen=True, slots=True)
class LayerSpec:
    layer_id: str
    in_features: int
    out_features: int
    rank: int
    alpha: float
    pool_size: int
    bias: bool

    @classmethod
    def from_json(cls, data: object) -> LayerSpec:
        if type(data) is not dict or set(data) != {
            "id", "in_features", "out_features", "rank", "alpha", "pool_size", "bias",
        }:
            raise InferenceCLIError("deployment layer fields do not match schema v1")
        name = data["id"]
        if type(name) is not str or not 0 < len(name) <= 256:
            raise InferenceCLIError("layer id must be a nonempty string")
        input_width = _bounded_int(data["in_features"], "in_features", MAX_WIDTH)
        output_width = _bounded_int(data["out_features"], "out_features", MAX_WIDTH)
        rank = _bounded_int(data["rank"], "rank", min(MAX_RANK, input_width, output_width))
        pool = _bounded_int(data["pool_size"], "pool_size", MAX_POOL)
        if type(data["bias"]) is not bool:
            raise InferenceCLIError("bias must be a boolean")
        return cls(name, input_width, output_width, rank, _finite_float(data["alpha"], "alpha"), pool, data["bias"])

    def tensor_shapes(self) -> dict[str, tuple[int, ...]]:
        shapes = {
            f"{self.layer_id}.base_linear.weight": (self.out_features, self.in_features),
            f"{self.layer_id}.A_prime": (self.in_features, self.rank),
            f"{self.layer_id}.B_prime": (self.rank, self.out_features),
        }
        if self.bias:
            shapes[f"{self.layer_id}.base_linear.bias"] = (self.out_features,)
        return shapes


def parse_config(payload: bytes) -> tuple[LayerSpec, ...]:
    data = _parse_json(payload, "deployment config")
    if type(data) is not dict or set(data) != {"version", "layers"}:
        raise InferenceCLIError("deployment config fields do not match schema v1")
    if type(data["version"]) is not int or data["version"] != 1:
        raise InferenceCLIError("unsupported deployment config version")
    entries = data["layers"]
    if type(entries) is not list or not 0 < len(entries) <= MAX_LAYERS:
        raise InferenceCLIError(f"layers must be a nonempty list of at most {MAX_LAYERS} entries")
    specs = tuple(LayerSpec.from_json(entry) for entry in entries)
    if len({spec.layer_id for spec in specs}) != len(specs):
        raise InferenceCLIError("deployment layer IDs must be unique")
    if any(a.out_features != b.in_features for a, b in zip(specs, specs[1:])):
        raise InferenceCLIError("sequential layer dimensions do not match")
    total_values = sum(
        sum(math.prod(shape) for shape in spec.tensor_shapes().values())
        + spec.pool_size * (spec.rank * spec.rank + spec.out_features)
        for spec in specs
    )
    if total_values > MAX_TENSOR_VALUES:
        raise InferenceCLIError("deployment exceeds the supported CPU tensor budget")
    return specs


def parse_input(payload: bytes, input_width: int) -> Tensor:
    data = _parse_json(payload, "input")
    if type(data) is not list or not 0 < len(data) <= MAX_ROWS:
        raise InferenceCLIError(f"input must be a nonempty list of at most {MAX_ROWS} rows")
    if any(type(row) is not list or len(row) != input_width for row in data):
        raise InferenceCLIError(f"each input row must contain {input_width} numbers")
    rows = [[_finite_float(value, "input entry") for value in row] for row in data]
    return torch.tensor(rows, dtype=torch.float32, device="cpu")


class _LinearStack(nn.Module):
    def __init__(self, blocks: list[BasisShieldLoRAV2]) -> None:
        super().__init__()
        self._blocks = nn.ModuleList(blocks)

    def forward(self, x: Tensor, context: InferenceContext) -> Tensor:
        for block in self._blocks:
            x = block(x, context=context)
            if not torch.isfinite(x).all().item():
                raise InferenceCLIError("inference produced a nonfinite output")
        return x


def _bind_stack(artifact: bytes, specs: tuple[LayerSpec, ...], secret: bytes) -> _LinearStack:
    # This function is invoked only by ArtifactLoad, after exact-byte verification.
    try:
        state = torch.load(io.BytesIO(artifact), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise InferenceCLIError("checkpoint is not a supported tensor-only PyTorch state dict") from exc
    expected = {name: shape for spec in specs for name, shape in spec.tensor_shapes().items()}
    if type(state) not in (dict, OrderedDict) or set(state) != set(expected):
        raise InferenceCLIError("checkpoint tensors do not match the deployment layer schema")
    for name, shape in expected.items():
        value = state[name]
        if (
            type(value) is not Tensor or value.device.type != "cpu" or value.layout != torch.strided
            or value.dtype != torch.float32 or tuple(value.shape) != shape
            or not torch.isfinite(value).all().item()
        ):
            raise InferenceCLIError(f"checkpoint tensor {name!r} must be finite CPU FP32 with shape {shape}")

    blocks: list[BasisShieldLoRAV2] = []
    for spec in specs:
        base = nn.Linear(spec.in_features, spec.out_features, bias=spec.bias, dtype=torch.float32, device="cpu")
        layer = BasisShieldLoRAV2(
            base, spec.rank, lora_alpha=spec.alpha, use_native_extension=False,
        )
        prefix = spec.layer_id + "."
        layer.load_state_dict({name[len(prefix):]: state[name] for name in spec.tensor_shapes()}, strict=True)
        key = BasisShieldV2Key.from_secret(
            secret, spec.layer_id, spec.in_features, spec.out_features, spec.rank, pool_size=spec.pool_size,
        )
        layer.bind_weights(key, prev_layer=blocks[-1] if blocks else None)
        blocks.append(layer)
    return _LinearStack(blocks).eval().requires_grad_(False)


def _require_numpy() -> None:
    try:
        import numpy  # noqa: F401, optional requirement checked at command execution
    except ImportError as exc:
        raise InferenceCLIError('install the v2 extra (for example: pip install "llmsafettn[v2]")') from exc


def _build_ready(
    artifact: bytes, manifest: bytes, signature: bytes, public_key: bytes,
    secret: bytes, specs: tuple[LayerSpec, ...], *, timed: bool,
) -> tuple[ReadyRelease[_LinearStack], dict[str, float]]:
    _require_numpy()
    if not 32 <= len(secret) <= MAX_SECRET_BYTES:
        raise InferenceCLIError(f"runtime secret must contain 32 to {MAX_SECRET_BYTES} raw bytes")
    candidate: ArtifactLoad[_LinearStack] = ArtifactLoad(artifact, manifest, signature)
    timings: dict[str, float] = {}
    start = time.perf_counter() if timed else 0.0
    candidate.verify(public_key, tuple(spec.layer_id for spec in specs))
    if timed:
        timings["verify_seconds"] = time.perf_counter() - start
        start = time.perf_counter()
    candidate.bind(lambda verified, _: _bind_stack(verified, specs, secret))
    if timed:
        timings["bind_seconds"] = time.perf_counter() - start
    return candidate.mark_ready(), timings


def _infer(
    ready: ReadyRelease[_LinearStack], inputs: Tensor, seed: int, *,
    warmups: int = 0, repeats: int = 0, startup_timing: dict[str, float] | None = None,
) -> dict[str, object]:
    context = InferenceContext(seed)
    store: SnapshotStore[_LinearStack] = SnapshotStore()
    store.publish(ready)

    def operation() -> Tensor:
        snapshot = store.capture()
        with torch.inference_mode():
            return snapshot.payload(inputs, context)

    result: dict[str, object] = {
        "backend": "torch-cpu-reference", "state": "ready",
        "schema_version": ready.manifest.schema_version, "output": operation().tolist(),
    }
    if repeats:
        from .timing import describe_runtime, measure_phase

        result["timing"] = {
            "startup": startup_timing or {},
            "inference": measure_phase("inference", operation, warmups=warmups, repeats=repeats).as_dict(),
            "runtime": describe_runtime("cpu"),
        }
    return result


def _smoke() -> dict[str, object]:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    # No release or user key is read; the signing and runtime keys are ephemeral.
    signer = Ed25519PrivateKey.generate()
    secret = os.urandom(32)
    keyspecs = (
        LayerSpec("layer.0", 2, 2, 1, 1.0, 3, True),
        LayerSpec("layer.1", 2, 1, 1, 1.0, 3, False),
    )
    state = {
        "layer.0.base_linear.weight": torch.tensor([[2.0, 0.0], [0.0, 3.0]], dtype=torch.float32),
        "layer.0.base_linear.bias": torch.tensor([1.0, -1.0], dtype=torch.float32),
        "layer.0.A_prime": torch.zeros((2, 1), dtype=torch.float32),
        "layer.0.B_prime": torch.zeros((1, 2), dtype=torch.float32),
        "layer.1.base_linear.weight": torch.tensor([[4.0, -2.0]], dtype=torch.float32),
        "layer.1.A_prime": torch.zeros((2, 1), dtype=torch.float32),
        "layer.1.B_prime": torch.zeros((1, 1), dtype=torch.float32),
    }
    stream = io.BytesIO()
    torch.save(state, stream)
    artifact = stream.getvalue()
    manifest = ReleaseManifest.from_artifact(artifact, [spec.layer_id for spec in keyspecs]).to_bytes()
    ready, timings = _build_ready(
        artifact, manifest, signer.sign(manifest), signer.public_key().public_bytes_raw(), secret,
        keyspecs, timed=False,
    )
    result = _infer(ready, parse_input(b"[[1.0, 2.0]]", 2), 0, startup_timing=timings)
    if result["output"] != [[2.0]]:
        raise InferenceCLIError("smoke result did not match the reference output")
    return result


def _serve(args: argparse.Namespace) -> dict[str, object]:
    specs = parse_config(_read_local(args.config, "deployment config", MAX_JSON_BYTES))
    inputs = parse_input(_read_local(args.input, "input", MAX_JSON_BYTES), specs[0].in_features)
    if not 0 <= args.warmups <= 100 or not 0 <= args.repeats <= 100 or (args.warmups and not args.repeats):
        raise InferenceCLIError("timing needs 1–100 repeats and 0–100 warmups")
    InferenceContext(args.seed)
    ready, timings = _build_ready(
        _read_local(args.artifact, "checkpoint", MAX_CHECKPOINT_BYTES),
        _read_local(args.manifest, "manifest", MAX_MANIFEST_BYTES),
        _read_local(args.signature, "signature", 64),
        _read_local(args.public_key, "trusted public key", 32),
        _read_local(args.secret_file, "runtime secret", MAX_SECRET_BYTES, private=True),
        specs, timed=bool(args.repeats),
    )
    return _infer(ready, inputs, args.seed, warmups=args.warmups, repeats=args.repeats, startup_timing=timings)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("smoke", help="run a signed synthetic CPU inference with ephemeral keys")
    run = commands.add_parser("run", help="verify and run a local CPU FP32 sequential stack")
    for flag, help_text in (
        ("artifact", "torch.save tensor-only state dict"), ("manifest", "canonical signed manifest bytes"),
        ("signature", "detached raw Ed25519 signature"), ("public-key", "operator-trusted raw Ed25519 public key"),
        ("secret-file", "operator-owned raw runtime secret; mode 0600 or stricter"),
        ("config", "independently trusted deployment JSON with ordered layer specs"),
        ("input", "JSON array of input rows"),
    ):
        run.add_argument(f"--{flag}", type=Path, required=True, help=help_text)
    run.add_argument("--seed", type=int, required=True, help="explicit uint64 inference position")
    run.add_argument("--warmups", type=int, default=0, help="optional inference warmups")
    run.add_argument("--repeats", type=int, default=0, help="optional timed inference repetitions")
    args = parser.parse_args(argv)
    try:
        result = _smoke() if args.command == "smoke" else _serve(args)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    except (ArtifactError, InferenceCLIError, TypeError, ValueError, RuntimeError, ImportError) as exc:
        print(f"inference refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
