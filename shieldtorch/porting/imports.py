"""Static import rewriting for the PyTorch namespaces that shieldtorch exposes.

Only ``torch``, ``torch.nn``, and ``torch.nn.functional`` are real alternate
module paths. Ordinary PyTorch attributes can still be imported via
``from torch import optim``, for example. Reject unsupported explicit
module paths rather than emit code that will fail to import.
"""

from __future__ import annotations

import ast

__all__ = ["PortingError", "rewrite_torch_imports"]

_MODULES = {
    "torch": "shieldtorch",
    "torch.nn": "shieldtorch.nn",
    "torch.nn.functional": "shieldtorch.nn.functional",
}


class PortingError(ValueError):
    """The source is outside the supported static porting contract."""


def _check_path(name: str, lineno: int) -> None:
    if name.startswith("torch.") and name not in _MODULES:
        raise PortingError(f"line {lineno}: unsupported PyTorch module path {name!r}")


class _TorchImports(ast.NodeTransformer):
    def visit_Import(self, node: ast.Import) -> ast.Import:
        updated = []
        for alias in node.names:
            name = alias.name
            if name not in _MODULES:
                updated.append(alias)
                continue
            if alias.asname is None:
                # A bare dotted import binds the top-level name in Python.
                # The facade eagerly exposes nn and nn.functional, so there
                # is no need to bind an extra shieldtorch name to load them.
                replacement = ast.alias(name="shieldtorch", asname="torch")
            else:
                replacement = ast.alias(name=_MODULES[name], asname=alias.asname)
            updated.append(ast.copy_location(replacement, alias))
        node.names = updated
        return node

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.ImportFrom:
        if node.level == 0 and node.module in _MODULES:
            node.module = _MODULES[node.module]
        return node


def rewrite_torch_imports(tree: ast.Module) -> ast.Module:
    """Rewrite supported PyTorch imports in an AST, in place.

    Relative imports and unrelated absolute imports are left intact. An
    unsupported absolute ``torch.*`` module path raises ``PortingError``
    before any rewrite. Input source is neither imported nor executed.
    """
    if not isinstance(tree, ast.Module):
        raise TypeError("expected an ast.Module")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _check_path(alias.name, alias.lineno)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module is not None:
            _check_path(node.module, node.lineno)
    _TorchImports().visit(tree)
    return tree
