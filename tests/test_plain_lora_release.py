"""Ordinary LoRA precision, gradients, aliases, and transactional injection."""

import math

import pytest
import torch
import torch.nn as nn

from src.layers import injector
from src.layers.injector import PlainLoRALinear, inject_plain_lora


def _linear(in_features=2, *, dtype=torch.float32):
    return nn.Linear(in_features, 1, bias=False, dtype=dtype)


def _pair():
    model = nn.Module()
    model.q_proj = _linear()
    model.v_proj = _linear()
    return model


def _assert_original(model, q, v):
    assert model.q_proj is q
    assert model.v_proj is v
    assert q.weight.requires_grad
    assert v.weight.requires_grad


def test_fp16_zero_adapter_is_noop_when_half_intermediate_would_overflow():
    base = _linear(dtype=torch.float16)
    with torch.no_grad():
        base.weight.zero_()
    wrapper = PlainLoRALinear(base, rank=1)
    with torch.no_grad():
        wrapper.A.fill_(1)
    x = torch.tensor([[40000.0, 40000.0]], dtype=torch.float16)
    assert torch.isinf(x @ wrapper.A).all()
    assert torch.equal(wrapper(x), base(x))


def test_fp16_scale_precedes_output_conversion():
    base = _linear(1, dtype=torch.float16)
    wrapper = PlainLoRALinear(base, rank=1, lora_alpha=1e-4, lora_dtype=torch.float32)
    with torch.no_grad():
        base.weight.zero_()
        wrapper.A.fill_(1)
        wrapper.B.fill_(4)
    x = torch.tensor([[32000.0]], dtype=torch.float16)
    assert torch.equal(wrapper(x), torch.tensor([[12.8]], dtype=torch.float16))


@pytest.mark.parametrize(("dtype", "large"), [(torch.float16, 2048.0), (torch.bfloat16, 256.0)])
def test_low_precision_add_rounds_only_final_output(dtype, large):
    base = _linear(dtype=dtype)
    wrapper = PlainLoRALinear(base, rank=1, lora_alpha=1.0)
    with torch.no_grad():
        base.weight.copy_(torch.tensor([[-1.0, 0.0]], dtype=dtype))
        wrapper.A.fill_(1)
        wrapper.B.fill_(1)
    x = torch.tensor([[large, 1.0]], dtype=dtype)
    assert torch.equal(wrapper(x), torch.tensor([[1.0]], dtype=dtype))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cpu_autocast_controls_base_but_not_adapter(dtype):
    base = _linear()
    wrapper = PlainLoRALinear(base, rank=1, lora_alpha=1e-4)
    with torch.no_grad():
        base.weight.zero_()
        wrapper.A.fill_(1)
        wrapper.B.fill_(4)
    x = torch.tensor([[16000.0, 16000.0]], requires_grad=True)
    with torch.autocast("cpu", dtype=dtype):
        assert base(x).dtype is dtype
        out = wrapper(x)
        # A second base operation still observes the caller's autocast scope.
        assert base(x).dtype is dtype
    assert out.dtype is dtype
    assert torch.equal(out, torch.tensor([[12.8]], dtype=dtype))
    out.sum().backward()
    for parameter in (base.weight, wrapper.A, wrapper.B, x):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) == parameter.grad.numel()


def test_fp64_adapter_remains_fp64():
    base = _linear(dtype=torch.float64)
    wrapper = PlainLoRALinear(base, rank=1, lora_alpha=1)
    with torch.no_grad():
        base.weight.copy_(torch.tensor([[-1.0, 0.0]], dtype=torch.float64))
        wrapper.A.fill_(1)
        wrapper.B.fill_(1)
    x = torch.tensor([[2**30, 1.0]], dtype=torch.float64)
    assert torch.equal(wrapper(x), torch.tensor([[1.0]], dtype=torch.float64))


def test_fan_in_uses_input_features():
    inputs = 4096
    w = PlainLoRALinear(_linear(inputs), rank=2)
    assert w.A.abs().max().item() <= 1 / math.sqrt(inputs)
    assert torch.count_nonzero(w.B) == 0


@pytest.mark.parametrize("kwargs", [
    {"lora_dtype": torch.int64}, {"lora_dtype": "float32"}, {"rank": 0},
    {"lora_alpha": float("nan")}, {"lora_alpha": float("inf")}, {"lora_alpha": True},
])
def test_invalid_configuration_leaves_model_unchanged(kwargs):
    model = _pair()
    q, v = model.q_proj, model.v_proj
    with pytest.raises((TypeError, ValueError)):
        inject_plain_lora(model, **kwargs)
    _assert_original(model, q, v)


def test_filter_that_raises_late_cannot_leave_partial_wrappers():
    model = _pair()
    q, v = model.q_proj, model.v_proj
    visited = []

    def filter_path(name):
        visited.append(name)
        if name == "v_proj":
            raise RuntimeError("predicate failed")
        return True

    with pytest.raises(RuntimeError, match="predicate failed"):
        inject_plain_lora(model, rank=1, name_filter=filter_path)
    assert visited == ["q_proj", "v_proj"]
    _assert_original(model, q, v)


def test_wrapper_construction_failure_cannot_freeze_or_install_partial_plan(monkeypatch):
    model = _pair()
    q, v = model.q_proj, model.v_proj
    original = PlainLoRALinear.__init__

    def construct(self, base, *args, **kwargs):
        if base is v:
            raise RuntimeError("allocation failed")
        original(self, base, *args, **kwargs)

    monkeypatch.setattr(injector.PlainLoRALinear, "__init__", construct)
    with pytest.raises(RuntimeError, match="allocation failed"):
        inject_plain_lora(model, rank=1)
    _assert_original(model, q, v)


def test_commit_error_restores_earlier_registered_slots():
    class Model(nn.Module):
        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if name == "v_proj" and isinstance(value, PlainLoRALinear):
                raise RuntimeError("registration failed")

    model = Model()
    model.q_proj, model.v_proj = q, v = _linear(), _linear()
    with pytest.raises(RuntimeError, match="registration failed"):
        inject_plain_lora(model, rank=1)
    _assert_original(model, q, v)


def test_all_selected_aliases_get_the_same_wrapper_and_keep_training_mode():
    model = nn.Module()
    base = _linear().eval()
    model.q_proj = model.v_proj = base
    model.training = True
    assert inject_plain_lora(model, rank=1) is model
    assert model.q_proj is model.v_proj
    assert model.q_proj.base_linear is base
    assert not model.q_proj.training
    assert not base.training
    assert model.training
    assert not base.weight.requires_grad
    assert model.q_proj.A.requires_grad and model.q_proj.B.requires_grad
    current = model.q_proj
    inject_plain_lora(model, rank=1)
    assert model.q_proj is current


def test_conflicting_paths_through_shared_parent_are_rejected_before_freezing():
    model = nn.Module()
    shared = nn.Module()
    base = shared.q_proj = _linear()
    model.left = model.right = shared
    with pytest.raises(ValueError, match="aliased"):
        inject_plain_lora(model, rank=1, name_filter=lambda path: path.startswith("left."))
    assert model.left.q_proj is model.right.q_proj is base
    assert base.weight.requires_grad


def test_cross_selection_parameter_tie_can_only_be_kept_without_freezing():
    model = nn.Module()
    model.q_proj = q = _linear()
    model.unselected = other = _linear()
    other.weight = q.weight

    with pytest.raises(ValueError, match="tied"):
        inject_plain_lora(model, rank=1)
    assert model.q_proj is q
    assert model.unselected is other
    assert q.weight is other.weight and q.weight.requires_grad

    inject_plain_lora(model, rank=1, freeze_base=False)
    assert model.q_proj.base_linear is q
    assert model.q_proj.base_linear.weight is other.weight
    assert other.weight.requires_grad


def test_selected_shared_parameters_stay_tied_when_frozen():
    model = _pair()
    model.v_proj.weight = model.q_proj.weight
    inject_plain_lora(model, rank=1)
    assert model.q_proj.base_linear.weight is model.v_proj.base_linear.weight
    assert not model.q_proj.base_linear.weight.requires_grad


def test_valid_filter_wraps_only_matching_path_and_retains_gradient_policy():
    model = _pair()
    q, v = model.q_proj, model.v_proj
    inject_plain_lora(model, rank=1, name_filter=lambda path: path == "v_proj")
    assert model.q_proj is q and q.weight.requires_grad
    assert model.v_proj.base_linear is v and not v.weight.requires_grad
    with torch.no_grad():
        model.v_proj.B.fill_(1)
    model.v_proj(torch.ones((1, 2))).sum().backward()
    assert model.v_proj.A.grad is not None
    assert model.v_proj.B.grad is not None
    assert v.weight.grad is None
