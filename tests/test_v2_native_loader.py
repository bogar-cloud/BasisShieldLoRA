"""Ordinary optional native loader behavior; no compiled kernel is run."""

from concurrent.futures import ThreadPoolExecutor
from threading import Condition, Event
from types import ModuleType, SimpleNamespace

import pytest

from experiments.v2_hash_chain import build_ext


_WAIT = 5


class _ObservedCondition(Condition):
    def __init__(self, waiting: Event) -> None:
        super().__init__()
        self._waiting = waiting

    def wait(self, timeout=None):
        self._waiting.set()
        return super().wait(timeout)


def test_cold_load_is_single_flight_and_force_joins_current_attempt():
    building = Event()
    waiting = Event()
    release = Event()
    module = ModuleType("test_extension")
    attempts = []

    def compile_extension(verbose, generation):
        attempts.append((verbose, generation))
        building.set()
        assert release.wait(_WAIT)
        return module

    loader = build_ext._NativeExtensionLoader(compile_extension)
    loader._condition = _ObservedCondition(waiting)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(loader.load)
        try:
            assert building.wait(_WAIT)
            second = pool.submit(loader.load, force_rebuild=True, verbose=True)
            assert waiting.wait(_WAIT)
            assert not second.done()
        finally:
            release.set()
        assert first.result(_WAIT) is second.result(_WAIT) is module
    assert loader.load() is module
    assert attempts == [(False, 0)]


def test_failed_refresh_preserves_cache_and_strict_waiter_gets_same_error():
    building = Event()
    waiting = Event()
    release = Event()
    module = ModuleType("working_extension")
    attempts = 0

    def compile_extension(_verbose, _generation):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return module
        building.set()
        assert release.wait(_WAIT)
        raise OSError("test cache is not writable")

    loader = build_ext._NativeExtensionLoader(compile_extension)
    assert loader.load() is module
    loader._condition = _ObservedCondition(waiting)
    with ThreadPoolExecutor(max_workers=2) as pool:
        refresh = pool.submit(loader.load, force_rebuild=True)
        try:
            assert building.wait(_WAIT)
            follower = pool.submit(loader.load, strict=True)
            assert waiting.wait(_WAIT)
            assert not follower.done()
        finally:
            release.set()
        assert refresh.result(_WAIT) is module
        with pytest.raises(build_ext.NativeExtensionError, match="cache is not writable"):
            follower.result(_WAIT)
    assert loader.load(strict=True) is module
    assert attempts == 2


def test_cold_failure_backoff_recovers_without_process_restart():
    now = 100.0
    module = ModuleType("fresh_extension")
    attempts = 0

    def compile_extension(_verbose, _generation):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("test toolchain is unavailable")
        return module

    loader = build_ext._NativeExtensionLoader(compile_extension, clock=lambda: now)
    assert loader.load() is None
    assert attempts == 1
    now = 129.0
    with pytest.raises(build_ext.NativeExtensionError, match="toolchain is unavailable"):
        loader.load(strict=True)
    assert attempts == 1
    now = 131.0
    assert loader.load() is None
    assert attempts == 2
    now = 190.0
    assert loader.load() is None
    assert attempts == 2
    now = 191.0
    assert loader.load(strict=True) is module
    assert attempts == 3


def test_force_retry_bypasses_backoff_and_forwards_verbose():
    module = ModuleType("fresh_extension")
    attempts = []

    def compile_extension(verbose, generation):
        attempts.append((verbose, generation))
        if not verbose:
            raise RuntimeError("initial test failure")
        return module

    loader = build_ext._NativeExtensionLoader(compile_extension, clock=lambda: 0.0)
    assert loader.load() is None
    assert loader.load(force_rebuild=True, strict=True, verbose=True) is module
    assert loader.load() is module
    assert attempts == [(False, 0), (True, 1)]


def test_interrupt_is_propagated_but_does_not_leave_build_pending():
    module = ModuleType("fresh_extension")
    attempts = 0

    def compile_extension(_verbose, _generation):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise KeyboardInterrupt
        return module

    loader = build_ext._NativeExtensionLoader(compile_extension)
    with pytest.raises(KeyboardInterrupt):
        loader.load()
    assert loader.load(force_rebuild=True) is module
    assert attempts == 2


@pytest.mark.parametrize(("platform", "optimization", "define"), [
    ("posix", "-O3", "-D"),
    ("nt", "/O2", "/D"),
])
def test_pytorch_loader_selects_cache_and_receives_platform_flags(
    monkeypatch, platform, optimization, define
):
    from torch.utils import cpp_extension

    module = ModuleType("test_extension")
    called = {}

    def load_inline(**kwargs):
        called.update(kwargs)
        return module

    monkeypatch.setattr(cpp_extension, "load_inline", load_inline)
    monkeypatch.setattr(build_ext, "os", SimpleNamespace(name=platform))
    assert build_ext._compile_native_extension(verbose=True, generation=0) is module
    assert "build_directory" not in called
    assert called["name"] == "basis_shield_v2_cpp"
    assert called["extra_cflags"] == [optimization]
    assert called["verbose"] is True
    assert build_ext._compile_native_extension(verbose=False, generation=1) is module
    assert called["extra_cflags"] == [optimization, define + "BASISSHIELD_BUILD_GENERATION=1"]


def test_diagnostic_entrypoint_surfaces_real_reason_and_nonzero_strict_exit(
    monkeypatch, capsys, caplog
):
    def compile_extension(_verbose, _generation):
        raise PermissionError("test cache is read-only")

    monkeypatch.setattr(build_ext, "_LOADER", build_ext._NativeExtensionLoader(compile_extension))
    assert build_ext._main([]) == 0
    assert "PyTorch fallback selected" in capsys.readouterr().out
    assert "test cache is read-only" in caplog.text
    with pytest.raises(SystemExit) as exc_info:
        build_ext._main(["--strict"])
    assert exc_info.value.code == 1
    stderr = capsys.readouterr().err
    assert "test cache is read-only" in stderr
    assert "compiler unavailable" not in stderr
