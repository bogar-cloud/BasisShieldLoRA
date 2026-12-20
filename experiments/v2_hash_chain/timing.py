"""Ordinary inference timing with explicit warm-up and synchronization.

A phase measures one repeatable operation. Setup, model loading and `ArtifactLoad`
state transitions must be timed separately or re-created for each trial.
"""

from __future__ import annotations

import math
import platform
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch

_BYTES_PER_GIB = 1024**3


def _noop() -> None:
    pass


@dataclass(frozen=True, slots=True)
class PhaseTiming:
    """Timing samples in seconds; p95 uses the nearest-rank definition."""

    name: str
    warmups: int
    repeats: int
    samples_seconds: tuple[float, ...]
    median_seconds: float
    p95_seconds: float

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serializable phase record with explicit units."""
        return {
            "name": self.name,
            "warmups": self.warmups,
            "repeats": self.repeats,
            "samples_seconds": list(self.samples_seconds),
            "median_seconds": self.median_seconds,
            "p95_seconds": self.p95_seconds,
        }


def measure_phase(
    name: str,
    operation: Callable[[], object],
    *,
    warmups: int = 1,
    repeats: int = 5,
    sync: Callable[[], None] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> PhaseTiming:
    """Measure warm steady-state latency, including device completion.

    `sync` is called before the start clock (to drain pending work) and
    after the operation but before the stop clock. The returned object is
    retained until synchronization completes; its disposal is not timed.
    Warm-ups never read the clock. Any failure propagates without reporting
    partial timing data. For CUDA work use :func:`device_synchronizer`.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("phase name must be nonempty")
    if type(warmups) is not int or warmups < 0:
        raise ValueError("warmups must be a non-negative integer")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")

    synchronize = sync if sync is not None else _noop
    for _ in range(warmups):
        synchronize()
        result = operation()
        synchronize()
        del result

    samples = []
    for _ in range(repeats):
        synchronize()
        start = clock()
        result = operation()
        synchronize()
        stop = clock()
        del result
        elapsed = stop - start
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("phase clock returned a nonfinite or negative duration")
        samples.append(elapsed)

    sorted_samples = sorted(samples)
    midpoint = repeats // 2
    median = sorted_samples[midpoint]
    if repeats % 2 == 0:
        lower = sorted_samples[midpoint - 1]
        median = lower + (median - lower) / 2.0
    p95_index = (95 * repeats + 99) // 100 - 1
    return PhaseTiming(
        name=name,
        warmups=warmups,
        repeats=repeats,
        samples_seconds=tuple(samples),
        median_seconds=median,
        p95_seconds=sorted_samples[p95_index],
    )


def _resolve_device(device: str | torch.device) -> torch.device:
    chosen = torch.device(device)
    if chosen.type == "cpu":
        return torch.device("cpu")
    if chosen.type != "cuda":
        raise ValueError(f"timing does not support device type {chosen.type!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    index = torch.cuda.current_device() if chosen.index is None else chosen.index
    if not 0 <= index < torch.cuda.device_count():
        raise ValueError(f"CUDA device index {index} is not available")
    return torch.device("cuda", index)


def device_synchronizer(device: str | torch.device) -> Callable[[], None] | None:
    """Return a CUDA synchronization callback, or `None` for synchronous CPU."""
    chosen = _resolve_device(device)
    if chosen.type == "cpu":
        return None

    def synchronize() -> None:
        torch.cuda.synchronize(chosen)

    return synchronize


def describe_runtime(device: str | torch.device) -> dict[str, object]:
    """Describe the actual device and runtime; never guess driver or phase peaks.

    CUDA memory counters are process-level PyTorch allocator values since
    their last reset, not system-wide GPU utilization or per-phase peaks.
    This function does not reset counters or synchronize the device.
    """
    chosen = _resolve_device(device)
    metadata: dict[str, object] = {
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "os": platform.system(),
        "architecture": platform.machine(),
        "device": str(chosen),
        "device_name": platform.processor() or platform.machine(),
        "torch_build_cuda_version": torch.version.cuda,
        "memory": None,
    }
    if chosen.type == "cuda":
        device_info = torch.cuda.get_device_properties(chosen)
        metadata["device_name"] = device_info.name
        values = {
            "device_capacity": int(device_info.total_memory),
            "torch_peak_allocated": int(torch.cuda.max_memory_allocated(chosen)),
            "torch_peak_reserved": int(torch.cuda.max_memory_reserved(chosen)),
        }
        metadata["memory"] = {
            "peak_scope": "process_since_last_allocator_stats_reset",
            "bytes": values,
            "gib": {key: value / _BYTES_PER_GIB for key, value in values.items()},
        }
    return metadata
