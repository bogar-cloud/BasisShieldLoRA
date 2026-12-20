#!/usr/bin/env python3
"""Compare two local ShieldTorch Qwen2 builds on the same verified arena and prompt.

Compile the native extension in each checkout first. Both workers share the
same arena by default; a separately trusted candidate can use a keyed layout.
This tool neither builds
code nor downloads weights. CUDA mode uses one physical GPU (nvidia-smi index
or UUID), exposed to each fresh worker as cuda:0. Results are JSON on stdout.
Generation samples include prefill, decode, and the final transfer of token IDs.
VRAM is the sampled whole-card maximum for each worker, including other apps.
Builds run sequentially; verification/load times are not cold-cache measurements.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.abc
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time


class _NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in {"torch", "transformers"}:
            raise ImportError(f"benchmark forbids importing {fullname!r}")
        return None


def _ids(text: str) -> list[int]:
    try:
        values = json.loads(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a JSON token-ID array") from exc
    if not isinstance(values, list) or not values or any(
        type(value) is not int or not 0 <= value < 2**63 for value in values
    ):
        raise argparse.ArgumentTypeError("expected a JSON array of nonnegative int64 token IDs")
    return values


def _positive(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive integer") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value

def _uint64(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an unsigned 64-bit integer") from exc
    if not 0 <= value < 2**64:
        raise argparse.ArgumentTypeError("expected an unsigned 64-bit integer")
    return value


def _gpu_stats(selector: str) -> dict:
    run = subprocess.run(
        [
            "nvidia-smi", "-i", selector,
            "--query-gpu=uuid,name,driver_version,memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True, text=True, timeout=5, check=True,
    )
    rows = list(csv.reader(io.StringIO(run.stdout), skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != 5:
        raise RuntimeError("nvidia-smi must report exactly one physical GPU")
    uuid, name, driver, total, used = rows[0]
    if not uuid.startswith("GPU-"):
        raise RuntimeError("expected a physical GPU UUID from nvidia-smi")
    return {
        "uuid": uuid, "name": name, "driver_version": driver,
        "total_mib": int(total), "used_mib": int(used),
    }


class _GpuSampler:
    """Whole-device polling independent of the model worker's Python GIL."""

    def __init__(self, uuid: str, interval_ms: int):
        self._uuid = uuid
        self._interval = interval_ms / 1000
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._error: Exception | None = None
        self._baseline = _gpu_stats(uuid)["used_mib"]
        self._peak = self._baseline
        self._samples = 0

    def _sample(self):
        try:
            while not self._stop.is_set():
                start = time.monotonic()
                sample = _gpu_stats(self._uuid)["used_mib"]
                self._peak = max(self._peak, sample)
                self._samples += 1
                self._stop.wait(max(0.0, self._interval - (time.monotonic() - start)))
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
            self._error = exc

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc_info):
        self._stop.set()
        self._thread.join()

    def result(self) -> dict:
        if self._error is not None:
            raise RuntimeError(f"nvidia-smi VRAM sampling failed: {self._error}") from self._error
        if not self._samples:
            raise RuntimeError("nvidia-smi collected no in-run VRAM samples")
        return {
            "baseline_mib": self._baseline, "peak_mib": self._peak,
            "peak_above_baseline_mib": self._peak - self._baseline,
            "samples": self._samples,
        }


def _worker(spec: dict) -> dict:
    checkout = Path(spec["checkout"]).resolve(strict=True)
    sys.path.insert(0, str(checkout))
    sys.meta_path.insert(0, _NoTorch())

    import numpy as np
    from shieldtorch import _core
    from shieldtorch.bundle import BundleGate
    from shieldtorch.manifest import BundleManifest
    from shieldtorch.native_model import NativeCausalLM
    from shieldtorch.qwen2_engine import Qwen2CausalLM

    core_path = Path(_core.__file__).resolve(strict=True)
    if not core_path.is_relative_to(checkout / "shieldtorch"):
        raise RuntimeError("worker did not import its checkout's native extension")
    device = spec["device"]
    if device == "cuda:0" and not _core.cuda_available(0):
        raise RuntimeError("CUDA device 0 is not available in this checkout build")

    def initialize(verified):
        options = {}
        if spec.get("key_file") is not None:
            from shieldtorch.pack_weights import _read_private_key
            options["key"] = _read_private_key(spec["key_file"])
        model = NativeCausalLM.from_pretrained(verified, device=device, **options)
        if not isinstance(model, Qwen2CausalLM) or model.device != device:
            raise RuntimeError(f"verified model did not load the native Qwen2 profile on {device}")
        return model

    manifest_bytes = Path(spec["trusted_manifest"]).read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != spec["manifest_sha256"]:
        raise RuntimeError("trusted manifest changed during the comparison")
    manifest = BundleManifest.from_bytes(manifest_bytes)
    start = time.perf_counter_ns()
    model = BundleGate(Path(spec["bundle"]), manifest).initialize(initialize)
    load_ns = time.perf_counter_ns() - start
    prompt = np.array([spec["input_ids"]], dtype=np.int64)
    budget = spec["max_new_tokens"]
    kwargs = {"eos_token_id": None} if spec["ignore_eos"] else {}
    if spec.get("prefill_seed") is not None:
        kwargs["prefill_seed"] = spec["prefill_seed"]
    new_ids = None
    samples = []

    for i in range(spec["warmup"] + spec["repeats"]):
        start = time.perf_counter_ns()
        # The API returns materialized host token IDs. Native CUDA copies
        # are synchronous at this boundary, so the timer includes device work.
        output = model.generate(prompt, max_new_tokens=budget, do_sample=False, **kwargs)
        elapsed = time.perf_counter_ns() - start
        if (
            output.ndim != 2 or output.shape[0] != 1
            or not prompt.shape[1] < output.shape[1] <= prompt.shape[1] + budget
            or not np.array_equal(output[:, :prompt.shape[1]], prompt)
        ):
            raise RuntimeError("generation returned invalid token IDs")
        tokens = output[0, prompt.shape[1]:].tolist()
        if spec["ignore_eos"] and len(tokens) != budget:
            raise RuntimeError("generation stopped early with EOS disabled")
        if new_ids is None:
            new_ids = tokens
        elif new_ids != tokens:
            raise RuntimeError("greedy token IDs varied across runs in one build")
        if i >= spec["warmup"]:
            samples.append(elapsed / 1e9)

    if any(name.partition(".")[0] in {"torch", "transformers"} for name in sys.modules):
        raise RuntimeError("benchmark imported PyTorch or Transformers")
    assert new_ids is not None
    median = statistics.median(samples)
    cuda_model = getattr(model, "_cuda_model", None)
    if device == "cpu":
        backend = "cpu"
    elif cuda_model is not None and isinstance(cuda_model, _core.CudaQwen2):
        backend = "cuda-resident"
    else:
        backend = "cuda-hybrid"
    return {
        "device": device,
        "execution_backend": backend,
        "native_binary_sha256": _sha256_file(core_path),
        "numpy_version": np.__version__,
        "verify_and_load_s": load_ns / 1e9,
        "generation_samples_s": samples,
        "generation_median_s": median,
        "end_to_end_tokens_per_s": len(new_ids) / median,
        "new_token_ids": new_ids,
        "torch_and_transformers_blocked": True,
    }


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _git_revision(checkout: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def _git_dirty(checkout: Path) -> bool | None:
    try:
        result = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(checkout), "status",
             "--porcelain=v1", "--untracked-files=normal", "--ignore-submodules=none"],
            capture_output=True, timeout=5, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(result.stdout)


def _run(spec: dict, checkout: Path, gpu: dict | None, interval_ms: int) -> dict:
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
    command = [sys.executable, "-I", str(Path(__file__).resolve()), "--worker"]
    options = dict(
        input=json.dumps({**spec, "checkout": str(checkout)}), env=env,
        cwd=checkout, capture_output=True, text=True,
    )
    if gpu is None:
        process = subprocess.run(command, **options)
        memory = None
    else:
        with _GpuSampler(gpu["uuid"], interval_ms) as sampler:
            process = subprocess.run(command, **options)
        memory = sampler.result() if process.returncode == 0 else None
    if process.returncode:
        raise RuntimeError(f"worker in {checkout} failed ({process.returncode}):\n{process.stderr.strip()}")
    report = json.loads(process.stdout)
    return {
        **report,
        "checkout_revision": _git_revision(checkout),
        "checkout_dirty": _git_dirty(checkout),
        "gpu_memory": memory,
    }


def _comparison(baseline: dict, candidate: dict, expected_ids: list[int] | None) -> dict:
    old_ids, new_ids = baseline["new_token_ids"], candidate["new_token_ids"]
    matches = old_ids == new_ids
    expected_matches = None if expected_ids is None else old_ids == expected_ids == new_ids
    comparable = matches and expected_matches is not False
    return {
        "same_new_token_ids": matches,
        "matches_expected_new_token_ids": expected_matches,
        "median_generation_speedup": (
            baseline["generation_median_s"] / candidate["generation_median_s"]
            if comparable else None
        ),
    }


def main() -> int:
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(_worker(json.load(sys.stdin))))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-checkout", type=Path, required=True)
    parser.add_argument("--candidate-checkout", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--trusted-manifest", type=Path, required=True)
    parser.add_argument("--candidate-bundle", type=Path, help="optional separately packed candidate bundle")
    parser.add_argument("--candidate-trusted-manifest", type=Path, help="trusted manifest for --candidate-bundle")
    parser.add_argument("--candidate-key-file", type=Path, help="private candidate key file; not reported")
    parser.add_argument("--candidate-prefill-seed", type=_uint64, help="explicit candidate prefill layout seed")
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--input-ids", type=_ids, help="flat JSON token-ID array")
    prompt.add_argument("--input-ids-file", type=Path, help="file containing a flat JSON token-ID array")
    parser.add_argument("--expected-new-token-ids", type=_ids, help="optional expected flat JSON array")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--gpu", default="0", help="physical nvidia-smi index or UUID in CUDA mode")
    parser.add_argument("--sample-interval-ms", type=_positive, default=50)
    parser.add_argument("--max-new-tokens", type=_positive, default=16)
    parser.add_argument("--ignore-eos", action="store_true", help="run exactly the requested token budget")
    parser.add_argument("--warmup", type=_positive, default=1)
    parser.add_argument("--repeats", type=_positive, default=5)
    args = parser.parse_args()
    try:
        if args.sample_interval_ms < 20:
            raise ValueError("use a sampling interval of at least 20 ms")
        input_ids = (
            args.input_ids if args.input_ids_file is None
            else _ids(args.input_ids_file.read_text(encoding="utf-8"))
        )
        manifest = args.trusted_manifest.resolve(strict=True)
        spec = {
            "bundle": str(args.bundle.resolve(strict=True)),
            "trusted_manifest": str(manifest),
            "manifest_sha256": _sha256_file(manifest),
            "input_ids": input_ids,
            "device": "cuda:0" if args.device == "cuda" else "cpu",
            "max_new_tokens": args.max_new_tokens,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "ignore_eos": args.ignore_eos,
        }
        if (args.candidate_bundle is None) != (args.candidate_trusted_manifest is None):
            raise ValueError("--candidate-bundle and --candidate-trusted-manifest are required together")
        candidate_spec = spec.copy()
        if args.candidate_bundle is not None:
            candidate_manifest = args.candidate_trusted_manifest.resolve(strict=True)
            candidate_spec.update(
                bundle=str(args.candidate_bundle.resolve(strict=True)),
                trusted_manifest=str(candidate_manifest),
                manifest_sha256=_sha256_file(candidate_manifest),
            )
        if args.candidate_key_file is not None:
            # Do not resolve symlinks before the worker's no-follow key reader.
            candidate_spec["key_file"] = os.path.abspath(args.candidate_key_file)
        if args.candidate_prefill_seed is not None:
            candidate_spec["prefill_seed"] = args.candidate_prefill_seed
        baseline_checkout = args.baseline_checkout.resolve(strict=True)
        candidate_checkout = args.candidate_checkout.resolve(strict=True)
        gpu = _gpu_stats(args.gpu) if args.device == "cuda" else None
        print("Benchmarking baseline build...", file=sys.stderr, flush=True)
        baseline = _run(spec, baseline_checkout, gpu, args.sample_interval_ms)
        print("Benchmarking candidate build...", file=sys.stderr, flush=True)
        candidate = _run(candidate_spec, candidate_checkout, gpu, args.sample_interval_ms)
        comparison = _comparison(baseline, candidate, args.expected_new_token_ids)
    except (argparse.ArgumentTypeError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")

    print(json.dumps({
        "schema_version": 1,
        "manifest_sha256": spec["manifest_sha256"],
        "candidate_manifest_sha256": candidate_spec["manifest_sha256"],
        "candidate_prefill_layout": args.candidate_prefill_seed is not None,
        "input_ids": spec["input_ids"],
        "max_new_tokens": spec["max_new_tokens"],
        "ignore_eos": spec["ignore_eos"],
        "warmup_per_build": spec["warmup"],
        "repeats_per_build": spec["repeats"],
        "gpu": None if gpu is None else {key: value for key, value in gpu.items() if key not in {"uuid", "used_mib"}},
        "target_vram_sample_interval_ms": None if gpu is None else args.sample_interval_ms,
        "baseline": baseline,
        "candidate": candidate,
        "comparison": comparison,
    }, indent=2))
    return 0 if comparison["median_generation_speedup"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
