"""Regression tests for the ordinary LoRA wrapper and injector."""

import pytest
import torch.nn as nn

from src.layers.injector import PlainLoRALinear, inject_plain_lora


@pytest.mark.parametrize(
    ("rank", "error"),
    [(0, ValueError), (-1, ValueError), (1.5, TypeError), (True, TypeError)],
)
def test_invalid_rank_leaves_target_unchanged(rank, error):
    model = nn.Module()
    base = nn.Linear(2, 3)
    model.q_proj = base

    with pytest.raises(error, match="rank"):
        PlainLoRALinear(base, rank=rank)
    with pytest.raises(error, match="rank"):
        inject_plain_lora(model, rank=rank)

    assert model.q_proj is base
    assert all(parameter.requires_grad for parameter in base.parameters())


@pytest.mark.parametrize("training", [False, True])
def test_wrapper_preserves_target_training_mode(training):
    model = nn.Module()
    base = nn.Linear(2, 3).train(training)
    model.q_proj = base
    # Deliberately keep the parent and the target in different modes.
    model.training = not training

    inject_plain_lora(model, rank=1)

    assert isinstance(model.q_proj, PlainLoRALinear)
    assert model.q_proj.training is training
    assert model.q_proj.base_linear.training is training
    assert model.training is not training
