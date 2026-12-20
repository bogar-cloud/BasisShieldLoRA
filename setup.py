"""Build the Linux/Windows C++20 extension and optional CUDA profile."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path

from setuptools import setup

ROOT = Path(__file__).resolve().parent
BINDINGS = ("verify", "steps", "roles", "operators", "arena", "basis")
QWEN_BINDINGS = ("qwen_rope", "qwen_cache", "qwen_attention", "qwen_swiglu", "qwen_decode")
CUDA_SOURCES = ("cuda_ops", "cuda_qwen2_runtime", "cuda_qwen2_kernels")


@dataclass(frozen=True)
class _CudaToolchain:
    nvcc: str
    include_dirs: tuple[str, ...]
    library_dirs: tuple[str, ...]
    architectures: tuple[str, ...]
    host_compiler: str | None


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


def _cuda_toolchain(*, windows: bool) -> _CudaToolchain:
    explicit_root = os.environ.get("CUDA_HOME") or (os.environ.get("CUDA_PATH") if windows else None)
    explicit_nvcc = os.environ.get("NVCC")
    if explicit_nvcc:
        nvcc = shutil.which(os.path.expanduser(explicit_nvcc))
    elif explicit_root:
        nvcc = shutil.which(str(Path(explicit_root).expanduser() / "bin" / ("nvcc.exe" if windows else "nvcc")))
    else:
        nvcc = shutil.which("nvcc") or (None if windows else shutil.which("/usr/local/cuda/bin/nvcc"))
    if not nvcc:
        raise RuntimeError(
            "SHIELDTORCH_CUDA=1 requires NVIDIA nvcc. Install the CUDA Toolkit "
            "and set CUDA_HOME or NVCC; omit SHIELDTORCH_CUDA for a CPU-only build"
        )

    compiler = Path(nvcc).resolve()
    root = Path(explicit_root).expanduser().resolve() if explicit_root else compiler.parent.parent
    triplet = sysconfig.get_config_var("MULTIARCH")
    roots = [root]
    if not windows and not explicit_root and Path(nvcc).absolute().parent == Path("/usr/bin"):
        # A distribution-managed nvcc may live behind a wrapper while the
        # accompanying headers and libraries are installed in normal /usr.
        roots.append(Path("/usr"))
    include_candidates: list[Path] = []
    library_candidates: list[Path] = []
    for candidate in roots:
        if windows:
            include_candidates.append(candidate / "include")
            library_candidates.extend([candidate / "lib" / "x64", candidate / "lib"])
            continue
        target_dirs = sorted((candidate / "targets").glob("*-linux"))
        include_candidates.extend([candidate / "include", *(d / "include" for d in target_dirs)])
        library_candidates.extend([candidate / "lib64", candidate / "lib", *(d / "lib" for d in target_dirs)])
        if triplet:
            library_candidates.append(candidate / "lib" / triplet)

    def matching(paths: list[Path], files: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(dict.fromkeys(str(path) for path in paths if any((path / f).is_file() for f in files)))

    includes = matching(include_candidates, ("cuda_runtime.h", "cublas_v2.h"))
    library_names = ("cudart.lib", "cublas.lib") if windows else ("libcudart.so", "libcublas.so")
    libs = matching(library_candidates, library_names)
    if not all(any((Path(path) / f).is_file() for path in includes) for f in ("cuda_runtime.h", "cublas_v2.h")):
        raise RuntimeError("CUDA runtime and cuBLAS development headers are missing; check CUDA_HOME")
    if not all(any((Path(path) / f).is_file() for path in libs) for f in library_names):
        raise RuntimeError("CUDA runtime and cuBLAS linker libraries are missing; check CUDA_HOME")

    arch_text = os.environ.get("SHIELDTORCH_CUDA_ARCH", "75")
    arch = tuple(dict.fromkeys(part.strip() for part in arch_text.replace(";", ",").split(",")))
    if not arch or not all(re.fullmatch(r"[1-9][0-9]{1,2}", item) for item in arch):
        raise RuntimeError("SHIELDTORCH_CUDA_ARCH must be a comma-separated list such as 75 or 75,86")
    host_override = os.environ.get("CUDAHOSTCXX")
    host_compiler = shutil.which(os.path.expanduser(host_override)) if host_override else None
    if host_override and not host_compiler:
        raise RuntimeError(f"CUDAHOSTCXX was not found: {host_override!r}")
    return _CudaToolchain(str(compiler), includes, libs, arch, host_compiler)


def _configuration() -> dict:
    cuda_requested = _flag("SHIELDTORCH_CUDA")
    if not _flag("SHIELDTORCH_BUILD_NATIVE", default=True):
        if _flag("SHIELDTORCH_SANITIZE") or cuda_requested:
            raise RuntimeError("SHIELDTORCH_SANITIZE and SHIELDTORCH_CUDA require a native build")
        return {}
    windows = sys.platform == "win32"
    if not windows and not sys.platform.startswith("linux"):
        raise RuntimeError(
            "the shieldtorch native build supports Linux and Windows; set SHIELDTORCH_BUILD_NATIVE=0 "
            "only to build the legacy Python facade"
        )

    from pybind11.setup_helpers import Pybind11Extension, build_ext

    if not windows:
        _available_compiler_environment()
    sanitize = _flag("SHIELDTORCH_SANITIZE")
    partial = _flag("SHIELDTORCH_DEV_PARTIAL_NATIVE")
    if windows and sanitize:
        raise RuntimeError("the combined ASan/UBSan build profile is available on Linux only")
    if cuda_requested and sanitize:
        raise RuntimeError("build SHIELDTORCH_CUDA and SHIELDTORCH_SANITIZE in separate environments")
    cuda = _cuda_toolchain(windows=windows) if cuda_requested else None
    cuda_relpaths = tuple(f"native/{name}.cu" for name in CUDA_SOURCES) if cuda else ()
    if missing_cuda := [path for path in cuda_relpaths if not (ROOT / path).is_file()]:
        raise RuntimeError("incomplete CUDA native sources: " + ", ".join(missing_cuda))
    core = tuple(name for name in BINDINGS if (ROOT / f"native/{name}.cpp").is_file())
    qwen = tuple(name for name in QWEN_BINDINGS if (ROOT / f"native/{name}.cpp").is_file())
    if not partial and core != BINDINGS:
        raise RuntimeError("incomplete native sources: " + ", ".join(sorted(set(BINDINGS) - set(core))))
    if not partial and qwen and qwen != QWEN_BINDINGS:
        raise RuntimeError("incomplete Qwen native sources: " + ", ".join(sorted(set(QWEN_BINDINGS) - set(qwen))))
    present = core + qwen

    macros = [(f"SHIELDTORCH_BIND_{name.upper()}", "1") for name in present]
    if cuda:
        macros.append(("SHIELDTORCH_BIND_CUDA", "1"))
    if windows:
        macros.extend((("NOMINMAX", "1"), ("WIN32_LEAN_AND_MEAN", "1")))
    compile_flags = ["/O2", "/utf-8"] if windows else ["-O3", "-g0"]
    link_flags: list[str] = []
    if sanitize:
        macros.append(("SHIELDTORCH_SANITIZED", "1"))
        link_flags = ["-fsanitize=address,undefined"]
        compile_flags = ["-O1", "-g", "-fno-omit-frame-pointer", "-fno-sanitize-recover=all", *link_flags]

    class NativeBuildExt(build_ext):
        def _compile_cuda(self, extension, relpath):
            source = ROOT / relpath
            target = Path(self.build_temp) / Path(relpath).with_suffix(".obj" if windows else ".o")
            target.parent.mkdir(parents=True, exist_ok=True)
            dependencies = (source, *(ROOT / path for path in extension.depends))
            if self.force or not target.exists() or any(
                path.stat().st_mtime_ns > target.stat().st_mtime_ns for path in dependencies
            ):
                command = [
                    cuda.nvcc, "-std=c++20", "-O3", "-c", str(source), "-o", str(target),
                    "-Xcompiler=/MD,/O2,/EHsc,/utf-8" if windows else "-Xcompiler=-fPIC,-fvisibility=hidden,-g0",
                ]
                if cuda.host_compiler:
                    command.extend(["-ccbin", cuda.host_compiler])
                for arch in cuda.architectures:
                    command.extend(["-gencode", f"arch=compute_{arch},code=sm_{arch}"])
                runtime_includes = (sysconfig.get_path("include"), sysconfig.get_path("platinclude"))
                for path in dict.fromkeys((*extension.include_dirs, *cuda.include_dirs, *runtime_includes)):
                    if path:
                        command.extend(["-I", path])
                for name, value in extension.define_macros:
                    command.append(f"-D{name}" if value is None else f"-D{name}={value}")
                self.spawn(command)
            extension.extra_objects = list(dict.fromkeys((*extension.extra_objects, str(target))))

        def build_extension(self, extension):
            # Distutils uses source timestamps, not compiler flags, to decide
            # whether a rebuild is needed. Never relabel a cached sanitizer
            # binary as a Release build or vice versa.
            stamp = Path(self.build_temp) / "shieldtorch-build-profile"
            profile = ("asan-ubsan" if sanitize else "release") + ":" + ",".join(present)
            profile += ":cpu" if cuda is None else ":" + repr(cuda)
            try:
                current = stamp.read_text(encoding="utf-8")
            except FileNotFoundError:
                current = ""
            if current != profile:
                self.force = True
                self.compiler.force = True
            for path in cuda_relpaths:
                self._compile_cuda(extension, path)
            super().build_extension(extension)
            if not windows and not sanitize:
                strip = shutil.which("strip")
                if strip is None:
                    raise RuntimeError("release build requires binutils strip")
                subprocess.run([strip, "--strip-unneeded", self.get_ext_fullpath(extension.name)], check=True)
            stamp.parent.mkdir(parents=True, exist_ok=True)
            stamp.write_text(profile, encoding="utf-8")

    return {
        "ext_modules": [Pybind11Extension(
            "shieldtorch._core",
            ["native/bindings.cpp", *(f"native/{name}.cpp" for name in present)],
            depends=sorted(
                p.relative_to(ROOT).as_posix()
                for p in (ROOT / "native").rglob("*")
                if p.is_file() and p.suffix in (".h", ".hpp")
            ) + list(cuda_relpaths),
            cxx_std=20,
            include_dirs=[str(ROOT / "native" / "include")],
            libraries=["bcrypt" if windows else "crypto", *(["cudart", "cublas"] if cuda else [])],
            library_dirs=list(cuda.library_dirs) if cuda else [],
            runtime_library_dirs=list(cuda.library_dirs) if cuda and not windows else [],
            define_macros=macros,
            extra_compile_args=compile_flags,
            extra_link_args=link_flags,
        )],
        "cmdclass": {"build_ext": NativeBuildExt},
    }


setup(**_configuration())
