import json
from types import SimpleNamespace

import pytest
import torch

from experiments.v2_hash_chain.timing import (
    describe_runtime,
    device_synchronizer,
    measure_phase,
)


def test_warmups_are_excluded_and_sync_fences_each_measurement():
    events = []
    times = iter((1.0, 3.0, 5.0, 6.0))

    def clock():
        events.append("clock")
        return next(times)

    result = measure_phase(
        "forward",
        lambda: events.append("operation"),
        warmups=2,
        repeats=2,
        sync=lambda: events.append("sync"),
        clock=clock,
    )

    assert events == ["sync", "operation", "sync"] * 2 + [
        "sync", "clock", "operation", "sync", "clock"
    ] * 2
    assert result.as_dict() == {
        "name": "forward",
        "warmups": 2,
        "repeats": 2,
        "samples_seconds": [2.0, 1.0],
        "median_seconds": 1.5,
        "p95_seconds": 2.0,
    }


def test_nearest_rank_p95_and_sample_order():
    expected = list(range(20, 0, -1))
    times = iter(value for length in expected for value in (0.0, float(length)))
    result = measure_phase(
        "f", lambda: None, warmups=0, repeats=20, clock=lambda: next(times)
    )
    assert result.samples_seconds == tuple(expected)
    assert result.median_seconds == 10.5
    assert result.p95_seconds == 19.0


@pytest.mark.parametrize("warmups,repeats", [(-1, 1), (0, 0), (False, 1), (0, True), (0.5, 1)])
def test_invalid_iteration_counts_do_not_run_operation(warmups, repeats):
    with pytest.raises(ValueError):
        measure_phase("f", lambda: pytest.fail("must not run"), warmups=warmups, repeats=repeats)


@pytest.mark.parametrize("times", [(2.0, 1.0), (0.0, float("nan")), (0.0, float("inf"))])
def test_invalid_clock_is_an_explicit_failure(times):
    clock_values = iter(times)
    with pytest.raises(ValueError, match="duration"):
        measure_phase("f", lambda: None, warmups=0, repeats=1, clock=lambda: next(clock_values))


def test_operation_failure_is_not_swallowed():
    def fail():
        raise RuntimeError("could not execute phase")

    with pytest.raises(RuntimeError, match="could not execute phase"):
        measure_phase("f", fail, warmups=0, repeats=1)


def test_cpu_runtime_is_serializable_and_does_not_call_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("must not call CUDA"))
    assert device_synchronizer("cpu") is None
    runtime = json.loads(json.dumps(describe_runtime(torch.device("cpu")), allow_nan=False))
    assert runtime["device"] == "cpu"
    assert runtime["memory"] is None
    assert runtime["python_version"]
    assert runtime["torch_version"] == str(torch.__version__)


def test_missing_cuda_is_explicit(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="not available"):
        device_synchronizer("cuda")


def test_injected_cuda_metadata_and_sync_use_requested_device(monkeypatch):
    requested = torch.device("cuda:1")
    calls = []

    def with_record(name, value):
        def action(device):
            calls.append((name, device))
            return value

        return action

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "synchronize", with_record("sync", None))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        with_record("properties", SimpleNamespace(name="injected", total_memory=4 * 1024**3)),
    )
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", with_record("allocated", 1024**3))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", with_record("reserved", 2 * 1024**3))

    sync = device_synchronizer("cuda")
    assert sync is not None
    sync()
    runtime = describe_runtime("cuda:1")

    assert runtime["device"] == "cuda:1"
    assert runtime["device_name"] == "injected"
    assert runtime["memory"] == {
        "peak_scope": "process_since_last_allocator_stats_reset",
        "bytes": {
            "device_capacity": 4 * 1024**3,
            "torch_peak_allocated": 1024**3,
            "torch_peak_reserved": 2 * 1024**3,
        },
        "gib": {"device_capacity": 4.0, "torch_peak_allocated": 1.0, "torch_peak_reserved": 2.0},
    }
    assert calls == [(name, requested) for name in ("sync", "properties", "allocated", "reserved")]
    with pytest.raises(ValueError, match="index"):
        device_synchronizer("cuda:2")
