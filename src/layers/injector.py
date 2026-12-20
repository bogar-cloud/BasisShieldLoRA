"""Recursive layer injection utilities for Qwen2 / Llama transformers."""

from __future__ import annotations

import math
import operator
from contextlib import nullcontext
from numbers import Real
from typing import Callable, Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from src.layers.basis_shield import BasisShieldKey, BasisShieldLoRA

TARGET_MODULES: Tuple[str, ...] = (
    "q_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _validate_plain_rank(rank: int) -> int:
    if isinstance(rank, bool):
        raise TypeError("rank must be a positive integer")
    try:
        rank = operator.index(rank)
    except TypeError as exc:
        raise TypeError("rank must be a positive integer") from exc
    if rank <= 0:
        raise ValueError("rank must be greater than zero")
    return rank


_PLAIN_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _validate_plain_dtype(dtype: torch.dtype, name: str) -> torch.dtype:
    if not isinstance(dtype, torch.dtype) or dtype not in _PLAIN_FLOAT_DTYPES:
        raise TypeError(f"{name} must be a supported real floating-point torch dtype")
    return dtype


def _validate_plain_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, Real):
        raise TypeError("lora_alpha must be a finite real number")
    try:
        alpha = float(alpha)
    except OverflowError as exc:
        raise ValueError("lora_alpha must be finite") from exc
    if not math.isfinite(alpha):
        raise ValueError("lora_alpha must be finite")
    return alpha


class PlainLoRALinear(nn.Module):
    """Ordinary LoRA with FP32 (or FP64) accumulation and base output dtype.

    The base linear operation retains its caller's autocast policy. The
    adapter arithmetic does not, and its scaled update is added before
    rounding the final output to the base result dtype. This does not make
    inputs outside the accumulation or output dtype's numeric range finite.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 16,
        lora_alpha: float = 16.0,
        lora_dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        rank = _validate_plain_rank(rank)
        lora_alpha = _validate_plain_alpha(lora_alpha)
        base_dtype = _validate_plain_dtype(base_linear.weight.dtype, "base_linear weight dtype")
        dt = _validate_plain_dtype(lora_dtype, "lora_dtype") if lora_dtype is not None else base_dtype
        self.base_linear = base_linear
        self.training = base_linear.training
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / rank

        dev = base_linear.weight.device
        self.A = nn.Parameter(torch.empty((self.in_features, rank), device=dev, dtype=dt))
        self.B = nn.Parameter(torch.zeros((rank, self.out_features), device=dev, dtype=dt))
        # A is stored as [in_features, rank] because the forward uses x @ A.
        nn.init.kaiming_uniform_(self.A.T, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base_linear(x)
        compute_dtype = (
            torch.float64
            if torch.float64 in (x.dtype, self.A.dtype, self.B.dtype, base_out.dtype)
            else torch.float32
        )
        autocast_off = (
            nullcontext() if x.device.type == "meta" else torch.autocast(x.device.type, enabled=False)
        )
        with autocast_off:
            low_rank = (x.to(compute_dtype) @ self.A.to(compute_dtype)) @ self.B.to(compute_dtype)
            return (base_out.to(compute_dtype) + self.scaling * low_rank).to(base_out.dtype)


def inject_plain_lora(
    model: nn.Module,
    rank: int = 16,
    lora_alpha: float = 16.0,
    target_modules: Sequence[str] = TARGET_MODULES,
    freeze_base: bool = True,
    lora_dtype: Optional[torch.dtype] = None,
    name_filter: Optional[Callable[[str], bool]] = None,
) -> nn.Module:
    """Plan all wrappers before changing the model, then replace and freeze.

    Fully selected aliases share one wrapper. A filter must select all paths
    to the same module or none. When freezing, a tied parameter cannot be
    shared by both selected and unselected modules. Call this on a model not
    simultaneously used or mutated elsewhere; name_filter must be read-only.
    """
    rank = _validate_plain_rank(rank)
    lora_alpha = _validate_plain_alpha(lora_alpha)
    if lora_dtype is not None:
        _validate_plain_dtype(lora_dtype, "lora_dtype")
    target_set = set(target_modules)

    selected: dict[int, nn.Linear] = {}
    unselected: set[int] = set()
    slots: dict[tuple[int, str], tuple[nn.Module, str, nn.Linear]] = {}
    parameter_owners: dict[int, set[int]] = {}
    ancestors: set[int] = set()

    def walk(parent: nn.Module, prefix: str, eligible: bool) -> None:
        marker = id(parent)
        if marker in ancestors:
            raise ValueError("cycle in model module graph")
        ancestors.add(marker)
        if freeze_base:
            for parameter in parent.parameters(recurse=False):
                parameter_owners.setdefault(id(parameter), set()).add(marker)
        # named_children() coalesces aliases and would omit filterable paths.
        for child_name, child in tuple(parent._modules.items()):
            if child is None:
                continue
            path = f"{prefix}.{child_name}" if prefix else child_name
            matched = False
            if isinstance(child, nn.Linear):
                matched = eligible and child_name in target_set and (
                    name_filter is None or bool(name_filter(path))
                )
                if matched:
                    selected[id(child)] = child
                    slots[(marker, child_name)] = (parent, child_name, child)
                else:
                    unselected.add(id(child))
            walk(
                child,
                path,
                eligible and not matched and not isinstance(child, (PlainLoRALinear, BasisShieldLoRA)),
            )
        ancestors.remove(marker)

    walk(model, "", not isinstance(model, (PlainLoRALinear, BasisShieldLoRA)))
    if unselected.intersection(selected):
        raise ValueError("conflicting selections for aliased nn.Linear; select every path or none")

    parameters: dict[int, tuple[nn.Parameter, bool]] = {}
    if freeze_base:
        for child in selected.values():
            for parameter in child.parameters(recurse=False):
                if parameter_owners[id(parameter)].difference(selected):
                    raise ValueError("cannot freeze a parameter tied to an unselected module")
                parameters[id(parameter)] = (parameter, parameter.requires_grad)

    wrappers = {
        marker: PlainLoRALinear(
            child, rank=rank, lora_alpha=lora_alpha, lora_dtype=lora_dtype
        )
        for marker, child in selected.items()
    }
    if any(parent._modules.get(name) is not child for parent, name, child in slots.values()):
        raise RuntimeError("model module graph changed during LoRA planning")

    changed_slots: list[tuple[nn.Module, str, nn.Linear]] = []
    try:
        for parent, name, child in slots.values():
            wrapper = wrappers[id(child)]
            changed_slots.append((parent, name, child))
            setattr(parent, name, wrapper)
            if parent._modules.get(name) is not wrapper:
                raise RuntimeError("module registration replaced the planned LoRA wrapper")
        for parameter, _ in parameters.values():
            parameter.requires_grad_(False)
    except BaseException:
        # Bypass registration hooks while restoring the exact original slots.
        for parent, name, child in reversed(changed_slots):
            parent._modules[name] = child
        for parameter, requires_grad in parameters.values():
            if parameter.requires_grad != requires_grad:
                parameter.requires_grad_(requires_grad)
        raise
    return model


def inject_basis_shield(
    model: nn.Module,
    secret: Union[str, bytes],
    rank: int = 16,
    lora_alpha: float = 16.0,
    target_modules: Sequence[str] = TARGET_MODULES,
    use_dynamic_q: bool = True,
    bind_key: bool = True,
    freeze_base: bool = True,
    lora_dtype: Optional[torch.dtype] = None,
    name_filter: Optional[Callable[[str], bool]] = None,
) -> Tuple[nn.Module, Dict[str, BasisShieldKey]]:
    """Recursively replace target nn.Linear or PlainLoRALinear layers with BasisShieldLoRA.

    If a matching child is already a ``PlainLoRALinear``, its trained ``A`` and
    ``B`` factors are converted directly into obfuscated ``A'`` and ``B'``
    without ever retaining ``A`` or ``B``.
    """
    target_set = set(target_modules)
    keys: Dict[str, BasisShieldKey] = {}

    def _recurse(parent: nn.Module, prefix: str) -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, PlainLoRALinear) and child_name in target_set:
                if name_filter is not None and not name_filter(full_name):
                    continue
                if freeze_base:
                    for p in child.base_linear.parameters():
                        p.requires_grad_(False)
                dt = lora_dtype if lora_dtype is not None else child.A.dtype
                key = BasisShieldKey.from_secret(
                    secret=secret,
                    layer_id=full_name,
                    in_features=child.in_features,
                    out_features=child.out_features,
                    rank=child.rank,
                    device=child.base_linear.weight.device,
                    dtype=dt,
                )
                shield = BasisShieldLoRA.from_plain_lora(
                    base_linear=child.base_linear,
                    A=child.A.detach(),
                    B=child.B.detach(),
                    key=key,
                    lora_alpha=child.lora_alpha,
                    use_dynamic_q=use_dynamic_q,
                    bind_key=bind_key,
                    lora_dtype=dt,
                )
                keys[full_name] = key
                setattr(parent, child_name, shield)
            elif isinstance(child, nn.Linear) and child_name in target_set:
                if name_filter is not None and not name_filter(full_name):
                    continue
                if freeze_base:
                    for p in child.parameters():
                        p.requires_grad_(False)
                dev = child.weight.device
                dt = lora_dtype if lora_dtype is not None else child.weight.dtype
                A = torch.empty((child.in_features, rank), device=dev, dtype=dt)
                nn.init.kaiming_uniform_(A, a=math.sqrt(5))
                B = torch.zeros((rank, child.out_features), device=dev, dtype=dt)
                key = BasisShieldKey.from_secret(
                    secret=secret,
                    layer_id=full_name,
                    in_features=child.in_features,
                    out_features=child.out_features,
                    rank=rank,
                    device=dev,
                    dtype=dt,
                )
                shield = BasisShieldLoRA.from_plain_lora(
                    base_linear=child,
                    A=A,
                    B=B,
                    key=key,
                    lora_alpha=lora_alpha,
                    use_dynamic_q=use_dynamic_q,
                    bind_key=bind_key,
                    lora_dtype=dt,
                )
                keys[full_name] = key
                setattr(parent, child_name, shield)
            elif not isinstance(child, BasisShieldLoRA):
                _recurse(child, full_name)

    _recurse(model, "")
    return model, keys
