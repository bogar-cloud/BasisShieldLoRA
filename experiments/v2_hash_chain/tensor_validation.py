"""Load-time tensor and numeric contracts for the v2 reference implementation."""

from __future__ import annotations

import math
import struct
from numbers import Real

import torch
from torch import Tensor, nn


_SUPPORTED_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def positive_int(name: str, value: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int (not bool)")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def finite_real(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number (not bool)")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def positive_fp32(name: str, value: float) -> float:
    """Validate magnitude without changing the scalar used by the caller."""
    result = finite_real(name, value)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    try:
        rounded = struct.unpack("=f", struct.pack("=f", result))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError(f"{name} must be representable as positive float32") from exc
    if not math.isfinite(rounded) or rounded <= 0:
        raise ValueError(f"{name} must be representable as positive float32")
    return result


def float_dtype(name: str, dtype: torch.dtype) -> None:
    if not isinstance(dtype, torch.dtype) or dtype not in _SUPPORTED_FLOAT_DTYPES:
        raise TypeError(f"{name} must be float16, bfloat16, float32, or float64")


def require_finite(name: str, value: Tensor) -> None:
    if not torch.isfinite(value.detach()).all().item():
        raise ValueError(f"{name} must contain only finite values")


def float_tensor(
    name: str,
    value: Tensor,
    *,
    ndim: int | None = None,
    shape: tuple[int, ...] | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
    finite: bool = True,
) -> None:
    if not isinstance(value, Tensor) or value.layout != torch.strided:
        raise TypeError(f"{name} must be a strided torch Tensor")
    if value.is_meta:
        raise ValueError(f"{name} must be materialized (not meta)")
    float_dtype(f"{name}.dtype", value.dtype)
    if dtype is not None and value.dtype != dtype:
        raise TypeError(f"{name}.dtype must be {dtype}")
    if (ndim is not None and value.ndim != ndim) or (
        shape is not None and tuple(value.shape) != shape
    ):
        expected = shape if shape is not None else f"{ndim} dimensions"
        raise ValueError(f"{name} shape must be {expected}, got {tuple(value.shape)}")
    if value.numel() == 0:
        raise ValueError(f"{name} must not be empty")
    if device is not None and value.device != device:
        raise ValueError(f"{name}.device must be {device}")
    if finite:
        require_finite(name, value)


def validate_linear(layer: nn.Linear) -> None:
    if not isinstance(layer, nn.Linear):
        raise TypeError("base_linear must be an nn.Linear")
    n_in = positive_int("base_linear.in_features", layer.in_features)
    n_out = positive_int("base_linear.out_features", layer.out_features)
    float_tensor("base_linear.weight", layer.weight, shape=(n_out, n_in))
    if layer.bias is not None:
        float_tensor(
            "base_linear.bias", layer.bias, shape=(n_out,),
            dtype=layer.weight.dtype, device=layer.weight.device,
        )


def validate_index_tensor(
    name: str, value: Tensor, size: int, device: torch.device
) -> None:
    if not isinstance(value, Tensor) or value.layout != torch.strided or value.dtype != torch.long:
        raise TypeError(f"{name} must be a strided int64 tensor")
    if value.is_meta or value.device != device or tuple(value.shape) != (size,):
        raise ValueError(f"{name} must have shape ({size},) on {device}")
    # Validate semantic range and permutation contents at bind time only.
    expected = torch.arange(size, dtype=torch.long, device=device)
    if not torch.equal(value.sort().values, expected):
        raise ValueError(f"{name} must be a permutation of integers from 0 to {size - 1}")
