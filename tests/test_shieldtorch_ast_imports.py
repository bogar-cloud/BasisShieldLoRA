"""Static imports and trusted, synthetic runtime smoke for the AST port."""

from __future__ import annotations

import ast
import sys
import textwrap

import pytest
import torch

import shieldtorch
from shieldtorch.porting.imports import PortingError, rewrite_torch_imports


def _run_fixture(source: str) -> dict[str, object]:
    tree = rewrite_torch_imports(ast.parse(textwrap.dedent(source)))
    namespace: dict[str, object] = {}
    exec(compile(tree, "<trusted fixture>", "exec"), namespace)
    return namespace


def test_rewrite_aliases_from_imports_and_standard_identity() -> None:
    namespace = _run_fixture("""
        import torch as t
        import torch.nn as n, math as m
        import torch.nn.functional as F
        from torch import Tensor, nn, optim
        from torch.nn import Linear as Dense
        from torch.nn.functional import relu

        def forward(x):
            return F.relu(t.add(x, 2))
    """)
    assert namespace["t"] is shieldtorch
    assert namespace["n"] is namespace["nn"] is shieldtorch.nn
    assert namespace["Dense"] is torch.nn.Linear
    assert namespace["Tensor"] is torch.Tensor
    assert namespace["optim"] is torch.optim
    assert namespace["F"] is torch.nn.functional
    assert namespace["relu"] is torch.nn.functional.relu
    assert torch.equal(namespace["forward"](torch.tensor([-3, 0])), torch.tensor([0, 2]))
    assert sys.modules["torch"] is torch
    assert "shieldtorch" not in namespace


@pytest.mark.parametrize("source", ["import torch", "import torch.nn", "import torch.nn.functional"])
def test_bare_imports_bind_only_top_level_torch(source: str) -> None:
    namespace = _run_fixture(source)
    assert namespace["torch"] is shieldtorch
    assert namespace["torch"].nn.Linear is torch.nn.Linear
    assert namespace["torch"].nn.functional.relu is torch.nn.functional.relu
    assert set(namespace) == {"__builtins__", "torch"}


@pytest.mark.parametrize(
    "source",
    [
        "import torch.optim as optim",
        "import math, torch.cuda.amp",
        "from torch.nn.modules import Linear",
        "from torch.utils.data import DataLoader",
    ],
)
def test_unsupported_absolute_submodule_has_clear_line_error_without_partial_rewrite(source: str) -> None:
    tree = ast.parse("import torch\n" + source)
    original = ast.dump(tree, include_attributes=True)
    with pytest.raises(PortingError, match=r"line 2: unsupported PyTorch module path 'torch\."):
        rewrite_torch_imports(tree)
    assert ast.dump(tree, include_attributes=True) == original


def test_relative_imports_strings_other_packages_and_already_converted_code_are_untouched() -> None:
    source = """
    from .torch import thing
    from ..torch.optim import Optimizer
    from torchvision import models
    import torchmetrics
    import shieldtorch as torch
    spec = "import torch.nn"
    """
    tree = ast.parse(textwrap.dedent(source))
    original = ast.dump(tree, include_attributes=True)
    assert rewrite_torch_imports(tree) is tree
    assert ast.dump(tree, include_attributes=True) == original


def test_transformed_ast_is_statically_compilable_without_executing_module_body() -> None:
    tree = ast.parse("raise RuntimeError('must not execute at conversion time')\nimport torch")
    rewrite_torch_imports(tree)
    compile(tree, "<unexecuted fixture>", "exec")
    assert ast.unparse(tree).endswith("import shieldtorch as torch")


def test_rejects_non_module_ast() -> None:
    with pytest.raises(TypeError, match="ast.Module"):
        rewrite_torch_imports(ast.parse("1", mode="eval"))
