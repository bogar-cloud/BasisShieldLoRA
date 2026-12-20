"""Build the Linux C++20 execution extension; the Python facade stays optional at runtime."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from setuptools import setup

ROOT = Path(__file__).resolve().parent
BINDINGS = ("verify", "steps", "roles", "operators", "arena", "basis")


def _flag(name: str, *, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    if value not in ("0", "1"):
        raise RuntimeError(f"{name} must be 0 or 1")
    return value == "1"


def _available_compiler_environment() -> None:
    # Some redistributable Python builds report their original clang compiler,
    # even on installations that provide only GCC. Keep explicit overrides and
    # configured available compilers; fall back to the system cc/c++ otherwise.
    for variable, system_default in (("CC", "cc"), ("CXX", "c++")):
        configured = shlex.split(sysconfig.get_config_var(variable) or "")
        if variable not in os.environ and configured and not shutil.which(configured[0]):
            executable = shutil.which(system_default)
            if executable:
                os.environ[variable] = shlex.join([executable, *configured[1:]])


def _configuration() -> dict:
    if not _flag("SHIELDTORCH_BUILD_NATIVE", default=True):
        if _flag("SHIELDTORCH_SANITIZE"):
            raise RuntimeError("SHIELDTORCH_SANITIZE requires a native build")
        return {}
    if not sys.platform.startswith("linux"):
        raise RuntimeError(
            "the shieldtorch native build requires Linux; set SHIELDTORCH_BUILD_NATIVE=0 "
            "only to build the legacy Python facade"
        )

    from pybind11.setup_helpers import Pybind11Extension, build_ext

    _available_compiler_environment()
    sanitize = _flag("SHIELDTORCH_SANITIZE")
    partial = _flag("SHIELDTORCH_DEV_PARTIAL_NATIVE")
    present = tuple(name for name in BINDINGS if (ROOT / f"native/{name}.cpp").is_file())
    if not partial and present != BINDINGS:
        raise RuntimeError("incomplete native sources: " + ", ".join(sorted(set(BINDINGS) - set(present))))

    macros = [(f"SHIELDTORCH_BIND_{name.upper()}", "1") for name in present]
    compile_flags = ["-O3", "-g0"]
    link_flags: list[str] = []
    if sanitize:
        macros.append(("SHIELDTORCH_SANITIZED", "1"))
        link_flags = ["-fsanitize=address,undefined"]
        compile_flags = ["-O1", "-g", "-fno-omit-frame-pointer", "-fno-sanitize-recover=all", *link_flags]

    class NativeBuildExt(build_ext):
        def build_extension(self, extension):
            # Distutils uses source timestamps, not compiler flags, to decide
            # whether a rebuild is needed. Never relabel a cached sanitizer
            # binary as a Release build or vice versa.
            stamp = Path(self.build_temp) / "shieldtorch-build-profile"
            profile = ("asan-ubsan" if sanitize else "release") + ":" + ",".join(present)
            try:
                current = stamp.read_text(encoding="ascii")
            except FileNotFoundError:
                current = ""
            if current != profile:
                self.force = True
                self.compiler.force = True
            super().build_extension(extension)
            if not sanitize:
                strip = shutil.which("strip")
                if strip is None:
                    raise RuntimeError("release build requires binutils strip")
                subprocess.run([strip, "--strip-unneeded", self.get_ext_fullpath(extension.name)], check=True)
            stamp.parent.mkdir(parents=True, exist_ok=True)
            stamp.write_text(profile, encoding="ascii")

    return {
        "ext_modules": [Pybind11Extension(
            "shieldtorch._core",
            ["native/bindings.cpp", *(f"native/{name}.cpp" for name in present)],
            depends=sorted(
                p.relative_to(ROOT).as_posix()
                for p in (ROOT / "native").rglob("*")
                if p.is_file() and p.suffix in (".h", ".hpp")
            ),
            cxx_std=20,
            libraries=["crypto"],
            define_macros=macros,
            extra_compile_args=compile_flags,
            extra_link_args=link_flags,
        )],
        "cmdclass": {"build_ext": NativeBuildExt},
    }


setup(**_configuration())
