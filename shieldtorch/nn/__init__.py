"""PyTorch neural-network layers with explicit BasisShield v2 opt-ins.

`Linear`, `RMSNorm` (where available), other standard layers, and functional
operations remain their original PyTorch implementations. Select
`ShieldedLinear` or `ShieldedRMSNorm` explicitly when configuring a protected
layer.
"""

from __future__ import annotations

import sys as _sys
from importlib import import_module as _import_module

import torch.nn as _nn

functional = _nn.functional
# Support both attribute access and import shieldtorch.nn.functional.
# Register only our alias; PyTorch's original module is left untouched.
_sys.modules[f"{__name__}.functional"] = functional

_SHIELDED = ("ShieldedLinear", "ShieldedRMSNorm")
__all__ = list(dict.fromkeys([*(name for name in vars(_nn) if not name.startswith("_")), *_SHIELDED]))


def __getattr__(name: str):
    """Delegate ordinary names; load the optional layer adapters on demand."""
    if name in _SHIELDED:
        return getattr(_import_module(f"{__name__}.layers"), name)
    return getattr(_nn, name)


def __dir__() -> list[str]:
    return sorted(set(globals()).union(dir(_nn), _SHIELDED))
