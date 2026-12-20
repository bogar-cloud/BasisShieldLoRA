"""Opt-in Qwen2 engine timing boundaries without involving dashboard state."""

import os
import time

import pytest

from test_shieldtorch_qwen_cuda import _PROMPT, _core, _load, _pack, np

_PHASES = ("prefill_start_ms", "prefill_ms", "decode_start_ms", "decode_ms", "ttft_ms")


@pytest.fixture(params=["cpu", "cuda:0"], ids=["cpu", "cuda"])
def device(request):
    if request.param == "cuda:0":
        available = getattr(_core, "cuda_available", None)
        if not available or not available(0):
            message = "native CUDA build and visible CUDA device 0 are required"
            if os.environ.get("SHIELDTORCH_REQUIRE_CUDA") == "1":
                pytest.fail(message)
            pytest.skip(message)
    return request.param


def _ordered(timing):
    assert 0.0 <= timing["prefill_start_ms"] <= timing["ttft_ms"]
    assert timing["prefill_ms"] >= 0.0
    assert timing["prefill_start_ms"] + timing["prefill_ms"] == pytest.approx(timing["ttft_ms"])
    assert timing["decode_start_ms"] == timing["ttft_ms"]
    assert timing["decode_ms"] >= 0.0
    assert timing["ttft_ms"] + timing["decode_ms"] <= timing["generation_ms"] + 1e-5


def test_native_cpu_profile_boundaries_include_actual_prefill_and_decode():
    calls = []

    def logits(ids):
        calls.append(ids.size)
        time.sleep(0.005)
        return np.array([0.0, 9.0, 2.0], dtype=np.float32)

    ids, timing = _core.qwen2_greedy_decode_profiled(
        np.array([0, 2], dtype=np.int64), 3, 3, (), logits,
    )
    assert calls == [2, 1, 1]
    np.testing.assert_array_equal(ids, [[0, 2, 1, 1, 1]])
    _ordered(timing)
    # Delays inside the real callback must appear in both spans; neither
    # value can be invented by, for example, dividing the wall time.
    assert timing["prefill_ms"] >= 4
    assert timing["decode_ms"] >= 8


def test_fp16_profile_matches_regular_ids_and_tracks_eos(device, tmp_path):
    root, manifest = _pack(tmp_path, dtype="float16", tied=True)
    model = _load(root, manifest, device)
    kwargs = {"max_new_tokens": 4, "prefill_seed": 12}
    expected = model.generate(_PROMPT, **kwargs)
    actual, timing = model.generate_profiled(_PROMPT, **kwargs)
    np.testing.assert_array_equal(actual, expected)
    assert actual.shape[1] == _PROMPT.size + 4
    _ordered(timing)
    assert timing["decode_ms"] > 0
    # Two layers, two KV heads of width eight, FP32 keys and values.
    assert timing["kv_cache_bytes"] == 2 * 2 * (_PROMPT.size + 3) * 2 * 8 * 4

    first = int(actual[0, _PROMPT.size])
    stopped, timing = model.generate_profiled(_PROMPT, eos_token_id=first, **kwargs)
    np.testing.assert_array_equal(stopped, actual[:, : _PROMPT.size + 1])
    _ordered(timing)
    assert timing["decode_ms"] == 0.0

    unchanged, timing = model.generate_profiled(_PROMPT, max_new_tokens=0)
    np.testing.assert_array_equal(unchanged, _PROMPT)
    assert all(timing[name] is None for name in _PHASES)
    assert timing["generation_ms"] >= 0.0
    assert timing["kv_cache_bytes"] == 0


def test_legacy_cpu_generation_does_not_read_timing_clock(tmp_path, monkeypatch):
    from shieldtorch import qwen2_engine

    root, manifest = _pack(tmp_path, dtype="float16", tied=False)
    model = _load(root, manifest, "cpu")

    def no_clock():
        pytest.fail("unprofiled generate() should not read a telemetry clock")

    monkeypatch.setattr(qwen2_engine, "perf_counter_ns", no_clock)
    assert model.generate(_PROMPT, max_new_tokens=3).shape[1] == _PROMPT.size + 3


def test_old_cpu_extension_can_report_only_generation_time(tmp_path, monkeypatch):
    root, manifest = _pack(tmp_path, dtype="float16", tied=True)
    model = _load(root, manifest, "cpu")
    expected = model.generate(_PROMPT, max_new_tokens=3)
    monkeypatch.delattr(_core, "qwen2_greedy_decode_profiled")
    output, timing = model.generate_profiled(_PROMPT, max_new_tokens=3)
    np.testing.assert_array_equal(output, expected)
    assert all(timing[name] is None for name in _PHASES)
    assert timing["generation_ms"] > 0.0


def test_cuda_memory_info_reports_device_bytes():
    available = getattr(_core, "cuda_available", None)
    if available is None or not available(0):
        if os.environ.get("SHIELDTORCH_REQUIRE_CUDA") == "1":
            pytest.fail("native CUDA build and visible CUDA device 0 are required")
        pytest.skip("native CUDA build and visible CUDA device 0 are required")
    free, total = _core.cuda_memory_info(0)
    assert type(free) is type(total) is int
    assert 0 <= free <= total and total > 0
    with pytest.raises(TypeError, match="must be an integer"):
        _core.cuda_memory_info(True)
