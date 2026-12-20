import ast

import pytest

from shieldtorch.porting.hooks import wrap_entry_points
from shieldtorch.porting.imports import PortingError
from shieldtorch.porting.native_ast import rewrite_native_imports


def _convert(source, *, init_name="build_model"):
    tree = rewrite_native_imports(ast.parse(source), init_name=init_name)
    compile(ast.fix_missing_locations(tree), "<native-test>", "exec")
    return ast.unparse(tree)


@pytest.mark.parametrize(
    "statement, constructor, expected_import, expected_call",
    [
        ("import torch", "torch.nn.Linear(weight)", "import shieldtorch.native_runtime as torch", "torch.Linear(weight)"),
        ("import torch as pt", "pt.nn.RMSNorm(weight, eps=0.1)", "import shieldtorch.native_runtime as pt", "pt.RMSNorm(weight, eps=0.1)"),
        ("import torch.nn", "torch.nn.Linear(weight)", "import shieldtorch.native_runtime as torch", "torch.Linear(weight)"),
        ("import numpy as np, torch.nn as nn", "nn.Linear(weight)", "import numpy as np, shieldtorch.native_runtime as nn", "nn.Linear(weight)"),
        ("from torch import nn as module", "module.RMSNorm(weight=weight)", "import shieldtorch.native_runtime as module", "module.RMSNorm(weight=weight)"),
        ("from torch.nn import Linear as Fused, RMSNorm", "Fused(weight=weight, bias=None)", "from shieldtorch.native_runtime import Linear as Fused, RMSNorm", "Fused(weight=weight, bias=None)"),
    ],
)
def test_native_layer_aliases(statement, constructor, expected_import, expected_call):
    generated = _convert(f"{statement}\nlayer = {constructor}\n")
    assert expected_import in generated
    assert expected_call in generated


def test_native_hf_alias_and_explicit_entry_points_without_execution():
    source = '''\
"""Trusted fixture."""
from __future__ import annotations
from transformers import AutoModelForCausalLM as Loader
from torch import nn
def init(bundle, key):
    return Loader.from_pretrained(bundle, config="native_config.json", key=key)
def handle_prompt(context):
    return context.user_text
def generate(model, x):
    return model.generate(x, max_new_tokens=2)
raise RuntimeError('not executed by the converter')
'''
    original = ast.parse(source)
    source_dump = ast.dump(original)
    converted = rewrite_native_imports(original, init_name="init")
    wrapped = wrap_entry_points(converted, init_name="init")
    generated = ast.unparse(ast.fix_missing_locations(wrapped))
    compile(generated, "<native-test>", "exec")
    assert ast.dump(original) == source_dump
    assert "from shieldtorch.native_model import NativeCausalLM as Loader" in generated
    assert "Loader.from_pretrained(bundle, config=" in generated
    assert "model.generate(x, max_new_tokens=2)" in generated
    assert "requires_verified_bundle" in generated and "requires_validated_roles" in generated
    assert "from transformers import" not in generated and "from torch import" not in generated


@pytest.mark.parametrize(
    "source, reason",
    [
        ("import torch.nn.functional as F", "unsupported import"),
        ("from torch import Tensor", "unsupported from-import"),
        ("import transformers", "unsupported import"),
        ("from transformers import AutoTokenizer", "unsupported from-import"),
        ("import torch\nx = torch.tensor([1])", "unsupported native profile reference"),
        ("from torch import nn\nclass Stack(nn.Module): pass", "unsupported native profile reference"),
        ("from torch import nn\nm = nn.Linear(4, 8)", "requires an explicit FP32 NumPy weight array"),
        ("from torch.nn import RMSNorm\nm = RMSNorm((4,))", "requires an explicit FP32 NumPy weight array"),
        ("from torch.nn import Linear\nm = Linear(in_features=4, out_features=8)", "requires an explicit FP32 NumPy weight array"),
        ("from torch import nn\nm = nn.Linear(weight, device='cuda')", "requires an explicit FP32 NumPy weight array"),
        ("from torch import nn\ndef f(nn): pass", "rebinding"),
        ("def f():\n    from torch import nn", "explicit top-level"),
        ("from transformers import AutoModelForCausalLM\ndef build_model(bundle):\n    return AutoModelForCausalLM.from_pretrained('org/qwen')", "verified bundle"),
        ("from transformers import AutoModelForCausalLM\ndef other(bundle):\n    return AutoModelForCausalLM.from_pretrained(bundle)", "verified bundle"),
        ("from transformers import AutoModelForCausalLM\ndef build_model(bundle):\n    return AutoModelForCausalLM.from_pretrained(bundle, device_map='cuda')", "config and key"),
        ("from transformers import AutoModelForCausalLM\ndef build_model(bundle):\n    f = AutoModelForCausalLM.from_pretrained\n    return f(bundle)", "called directly"),
    ],
)
def test_native_errors_are_static_and_do_not_mutate_input(source, reason):
    tree = ast.parse(source)
    original = ast.dump(tree)
    with pytest.raises(PortingError, match=reason):
        rewrite_native_imports(tree)
    assert ast.dump(tree) == original


def test_preserves_relative_imports_and_unrelated_python():
    source = "from .torch import tensor\nfrom helper import Linear\nname = 'import transformers'"
    assert _convert(source) == ast.unparse(ast.parse(source))
