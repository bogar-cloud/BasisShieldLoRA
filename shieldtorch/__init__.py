"""ShieldTorch namespace with a native core and a lazy PyTorch compatibility facade.

Importing the package, its native core, or its bundle helpers does not import
PyTorch. Standard tensor and ``nn`` names still return the genuine PyTorch
objects when an application opts into the compatibility facade.
"""

from __future__ import annotations

from importlib import import_module as _import_module
import os as _os

# CPython 3.8+ resolves extension dependencies using registered DLL search
# paths, not PATH. CPU builds require no setting; CUDA users can explicitly
# trust their NVIDIA toolkit's DLL directory for this process only.
if _os.name == "nt" and (_cuda_dll_dir := _os.environ.get("SHIELDTORCH_CUDA_DLL_DIR")):
    if not _os.path.splitdrive(_cuda_dll_dir)[0] or not _os.path.isabs(_cuda_dll_dir):
        raise ValueError("SHIELDTORCH_CUDA_DLL_DIR must be an absolute Windows path")
    _cuda_dll_handle = _os.add_dll_directory(_cuda_dll_dir)


def _legacy_torch():
    return _import_module("torch")


def __getattr__(name: str):
    """Resolve our own modules first, then delegate standard PyTorch names."""
    if name == "__all__":
        return list(dict.fromkeys([*_legacy_torch().__all__, "nn"]))
    if name.startswith("__") and name != "__version__":
        raise AttributeError(name)
    if name.isidentifier():
        local_name = f"{__name__}.{name}"
        try:
            return _import_module(local_name)
        except ModuleNotFoundError as exc:
            if exc.name != local_name or name == "_core":
                raise
    return getattr(_legacy_torch(), name)


def __dir__() -> list[str]:
    names = set(globals()).union({"nn", "_core"})
    try:
        names.update(dir(_legacy_torch()))
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
    return sorted(names)
