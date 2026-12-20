"""Functional checks for the opt-in paired native benchmark harness."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from scripts import benchmark_native_qwen2 as bench


@pytest.mark.parametrize("text", ["[]", "[true]", "[-1]", "[1.0]", "[[1]]", "[9223372036854775808]"])
def test_prompt_rejects_non_tokens(text):
    with pytest.raises(argparse.ArgumentTypeError):
        bench._ids(text)


def test_comparison_requires_exact_matching_ids():
    old = {"new_token_ids": [1, 2], "generation_median_s": 2.0}
    new = {"new_token_ids": [1, 2], "generation_median_s": 1.0}
    assert bench._comparison(old, new, [1, 2]) == {
        "same_new_token_ids": True,
        "matches_expected_new_token_ids": True,
        "median_generation_speedup": 2.0,
    }
    assert bench._comparison(old, new, [2, 1])["median_generation_speedup"] is None
    new["new_token_ids"] = [2, 1]
    result = bench._comparison(old, new, None)
    assert result["same_new_token_ids"] is False
    assert result["median_generation_speedup"] is None


def test_gpu_stats_and_peak_include_desktop_usage(monkeypatch):
    completed = threading.Event()
    usage = iter([844, 4353])

    def fake_run(command, **kwargs):
        assert command[:3] == ["nvidia-smi", "-i", "GPU-test"]
        assert kwargs["timeout"] == 5 and kwargs["check"]
        value = next(usage)
        if value == 4353:
            completed.set()
        return SimpleNamespace(stdout=f"GPU-test, NVIDIA GeForce GTX 1660 Ti, 615.71.09, 6144, {value}\n")

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    with bench._GpuSampler("GPU-test", 10_000) as sampler:
        assert completed.wait(1)
    assert sampler.result() == {
        "baseline_mib": 844, "peak_mib": 4353,
        "peak_above_baseline_mib": 3509, "samples": 1,
    }


def test_run_binds_worker_to_the_selected_gpu_uuid(monkeypatch, tmp_path):
    captured = {}

    class FakeSampler:
        def __init__(self, uuid, interval_ms):
            assert (uuid, interval_ms) == ("GPU-test", 50)

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            pass

        def result(self):
            return {"peak_mib": 4353}

    def fake_run(command, **kwargs):
        captured.update(kwargs)
        assert command[0] == sys.executable
        assert command[1] == "-I" and command[-1] == "--worker"
        return SimpleNamespace(stdout='{"execution_backend": "cuda-resident"}', returncode=0)

    monkeypatch.setattr(bench, "_GpuSampler", FakeSampler)
    monkeypatch.setattr(bench, "_git_revision", lambda path: "test-revision")
    monkeypatch.setattr(bench, "_git_dirty", lambda path: True)
    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "old-mask")
    result = bench._run({"device": "cuda:0"}, tmp_path, {"uuid": "GPU-test"}, 50)
    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-test"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "old-mask"
    assert captured["cwd"] == tmp_path
    assert result["gpu_memory"]["peak_mib"] == 4353
    assert result["checkout_revision"] == "test-revision"
    assert result["checkout_dirty"] is True


def test_checkout_dirty_reports_tracked_and_untracked_changes(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(checkout), *args],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout

    git("init")
    tracked = checkout / "model.py"
    tracked.write_text("model = 1\n", encoding="utf-8")
    (checkout / ".gitignore").write_text("*.so\n", encoding="utf-8")
    git("add", "model.py", ".gitignore")
    git("-c", "user.name=Benchmark Test", "-c", "user.email=benchmark@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "-m", "baseline")
    revision = bench._git_revision(checkout)
    assert revision == git("rev-parse", "HEAD").strip()
    (checkout / "native.so").touch()
    assert bench._git_dirty(checkout) is False

    tracked.write_text("model = 2\n", encoding="utf-8")
    assert bench._git_dirty(checkout) is True
    assert bench._git_revision(checkout) == revision
    git("checkout", "--", "model.py")

    (checkout / "untracked.py").touch()
    assert bench._git_dirty(checkout) is True
    assert bench._git_revision(checkout) == revision
    assert bench._git_dirty(tmp_path / "does not exist") is None



def test_benchmark_cli_rejects_invalid_ids_without_loading_native_code():
    cli = Path(bench.__file__).resolve()
    result = subprocess.run(
        [
            sys.executable, "-I", str(cli), "--baseline-checkout", "missing",
            "--bundle", "missing", "--trusted-manifest", "missing", "--input-ids", "[true]",
        ],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 2
    assert "nonnegative int64 token IDs" in result.stderr
