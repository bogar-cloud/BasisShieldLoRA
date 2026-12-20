"""Public facade and normal same-input verification for explicit v2 layers."""

from __future__ import annotations

import importlib

import torch

import shieldtorch as st
import shieldtorch.nn as nn
import shieldtorch.nn.functional as F
from experiments.v2_hash_chain.inference_state import InferenceContext
from experiments.v2_hash_chain.shield_v2 import (
    BasisShieldLoRAV2,
    BasisShieldV2Key,
    ShieldedRMSNorm as NativeShieldedRMSNorm,
)
from shieldtorch import Tensor


def test_standard_imports_delegate_to_real_pytorch_objects() -> None:
    assert Tensor is torch.Tensor
    assert st.tensor is torch.tensor
    assert st.matmul is torch.matmul
    assert st.linalg is torch.linalg
    assert st.nn is nn
    assert nn.Module is torch.nn.Module
    assert nn.Linear is torch.nn.Linear
    assert nn.RMSNorm is torch.nn.RMSNorm
    assert F is importlib.import_module("torch.nn.functional")
    assert nn.functional is F
    assert torch.nn is not nn


def test_ordinary_model_matches_pytorch_and_repeats() -> None:
    model = nn.Sequential(nn.Linear(2, 2, bias=False), nn.RMSNorm(2, eps=1e-6)).eval()
    with st.no_grad():
        model[0].weight.copy_(st.tensor([[2.0, 3.0], [-1.0, 0.5]]))
        model[1].weight.copy_(st.tensor([2.0, 3.0]))
    x = st.tensor([[1.0, 2.0], [3.0, -2.0]])
    with st.inference_mode():
        actual = model(x)
        assert st.equal(actual, model(x))
        expected = torch.nn.functional.rms_norm(
            torch.nn.functional.linear(x, model[0].weight),
            (2,),
            model[1].weight,
            1e-6,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_opt_in_shielded_linear_is_bitwise_repeatable_with_same_valid_inputs() -> None:
    assert issubclass(nn.ShieldedLinear, BasisShieldLoRAV2)
    base = nn.Linear(2, 1, bias=False)
    with st.no_grad():
        base.weight.copy_(st.tensor([[2.0, 3.0]]))
    key = BasisShieldV2Key.from_secret(
        b"unit-fixture-same-valid-key", "layer.0", 2, 1, 1, pool_size=4
    )
    a = st.tensor([[0.5], [1.0]])
    b = st.tensor([[2.0]])
    layer = nn.ShieldedLinear.from_plain_lora(base, a, b, key, lora_alpha=1).eval()
    assert isinstance(layer, nn.ShieldedLinear)
    layer.use_native_extension = False
    data = st.tensor([[1.0, 2.0], [-3.0, 1.0]])
    context = InferenceContext(17)
    with st.inference_mode():
        actual = layer(data, context=context)
        assert st.equal(actual, layer(data, context=context))
        torch.testing.assert_close(actual, base(data) + (data @ a) @ b)


def test_opt_in_shielded_rmsnorm_matches_normal_reference_and_repeats() -> None:
    assert issubclass(nn.ShieldedRMSNorm, NativeShieldedRMSNorm)
    base = nn.RMSNorm(3, eps=1e-6, dtype=st.float32)
    with st.no_grad():
        base.weight.copy_(st.tensor([2.0, 3.0, 4.0]))
    perm = st.tensor([2, 0, 1])
    signs = st.tensor([-1.0, 1.0, -1.0])
    layer = nn.ShieldedRMSNorm(base, perm, st.argsort(perm), signs)
    x = st.tensor([[1.0, 2.0, 3.0], [-3.0, 1.0, 2.0]])
    with st.inference_mode():
        prepared = x[..., perm] * signs
        outputs = layer(prepared)
        assert st.equal(outputs, layer(prepared))
        torch.testing.assert_close(outputs, base(x))
