"""A small PyTorch facade; ordinary operations still use PyTorch.

Use `import shieldtorch as torch` for standard top-level operations and
`import shieldtorch.nn as nn` for layers. Shielded layers are explicit opt-ins
in `nn`; importing this facade never patches the original PyTorch.
"""

from __future__ import annotations

import torch as _torch

from . import nn as nn

__all__ = list(dict.fromkeys([*_torch.__all__, "nn"]))


def __getattr__(name: str):
    """Return the original PyTorch object for a standard top-level name."""
    return getattr(_torch, name)


def __dir__() -> list[str]:
    return sorted(set(globals()).union(dir(_torch)))
