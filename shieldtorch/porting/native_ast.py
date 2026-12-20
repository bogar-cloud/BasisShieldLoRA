"""Static source rewrite for explicit, local native model profiles.

This is not a general PyTorch or Hugging Face compiler. In supported source,
the loader receives the initializer's verified bundle and can select a native
CPU or CUDA device by literal name. Standalone layer constructors receive FP32
NumPy weight arrays rather than PyTorch dimensions. Python source
must be trusted: neither converting it nor checking imports is sandboxing.
"""

from __future__ import annotations

import ast
import copy
import re

from .imports import PortingError

__all__ = ["rewrite_native_imports"]

_LAYERS = frozenset({"Linear", "RMSNorm"})
_CAUSAL_LOADERS = frozenset({"AutoModelForCausalLM", "Qwen2ForCausalLM"})
_CUDA_DEVICE = re.compile(r"cuda:(0|[1-9][0-9]{0,9})")
_MAX_CUDA_INDEX = (1 << 31) - 1
_RUNTIME = "shieldtorch.native_runtime"
_MODEL = "shieldtorch.native_model"


def _error(node: ast.AST, message: str) -> PortingError:
    return PortingError(f"line {getattr(node, 'lineno', '?')}: {message}")


def _dependency(path: str) -> bool:
    return path.split(".", 1)[0] in {"torch", "transformers"}


def _path(node: ast.AST) -> tuple[str, ...]:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return (node.id, *reversed(parts)) if isinstance(node, ast.Name) else ()


class _NativeProfile(ast.NodeTransformer):
    def __init__(self, tree: ast.Module, init_name: str) -> None:
        self.module_statements = {id(node) for node in tree.body}
        initializers = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == init_name]
        self.initializer = initializers[0] if len(initializers) == 1 else None
        self.in_initializer = False
        self.bindings: dict[str, str] = {}
        self.rewrites: dict[int, ast.stmt] = {}
        self.auto_calls: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                replacement = self._plan_import(node)
                if replacement is not None:
                    if id(node) not in self.module_statements:
                        raise _error(node, "native PyTorch/HF imports must be explicit top-level statements")
                    self.rewrites[id(node)] = replacement
        self._check_bindings(tree)

    def _bind(self, node: ast.AST, name: str, kind: str) -> None:
        existing = self.bindings.setdefault(name, kind)
        if existing != kind:
            raise _error(node, f"ambiguous native import binding {name!r}")

    def _plan_import(self, node: ast.Import | ast.ImportFrom) -> ast.stmt | None:
        if isinstance(node, ast.Import):
            names = []
            changed = False
            for alias in node.names:
                path = alias.name
                if not _dependency(path):
                    names.append(alias)
                    continue
                if path not in {"torch", "torch.nn"}:
                    raise _error(alias, f"unsupported import in native profile: {path!r}")
                name = alias.asname or "torch"
                kind = "nn" if path == "torch.nn" and alias.asname else "root"
                self._bind(alias, name, kind)
                names.append(ast.copy_location(ast.alias(name=_RUNTIME, asname=name), alias))
                changed = True
            return ast.copy_location(ast.Import(names=names), node) if changed else None

        module = node.module or ""
        if node.level or not _dependency(module):
            return None
        names = []
        if module == "torch" and all(alias.name == "nn" for alias in node.names):
            for alias in node.names:
                name = alias.asname or "nn"
                self._bind(alias, name, "nn")
                names.append(ast.copy_location(ast.alias(name=_RUNTIME, asname=name), alias))
            return ast.copy_location(ast.Import(names=names), node)
        if module == "torch.nn" and all(alias.name in _LAYERS for alias in node.names):
            for alias in node.names:
                self._bind(alias, alias.asname or alias.name, alias.name)
            return ast.copy_location(ast.ImportFrom(module=_RUNTIME, names=node.names, level=0), node)
        if module == "transformers" and all(alias.name in _CAUSAL_LOADERS for alias in node.names):
            for alias in node.names:
                name = alias.asname or alias.name
                self._bind(alias, name, "causal")
                names.append(ast.copy_location(ast.alias(name="NativeCausalLM", asname=name), alias))
            return ast.copy_location(ast.ImportFrom(module=_MODEL, names=names, level=0), node)
        raise _error(node, f"unsupported from-import in native profile: {module!r}")

    def _check_bindings(self, tree: ast.Module) -> None:
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                names = [node.id]
            elif isinstance(node, ast.arg):
                names = [node.arg]
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names = [node.name]
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                names = node.names
            elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
                names = [node.name]
            elif isinstance(node, ast.MatchMapping):
                names = [node.rest]
            elif isinstance(node, ast.Import):
                names = [a.asname or a.name.split(".", 1)[0] for a in node.names if not _dependency(a.name)]
            elif isinstance(node, ast.ImportFrom) and id(node) not in self.rewrites:
                names = [a.asname or a.name for a in node.names]
                if self.bindings and "*" in names:
                    raise _error(node, "star imports make native bindings ambiguous")
            if any(name in self.bindings for name in names):
                raise _error(node, "unsupported rebinding of a native import alias")

    def visit_Import(self, node: ast.Import) -> ast.stmt:
        return self.rewrites.get(id(node), node)

    visit_ImportFrom = visit_Import

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
        # Decorators and defaults execute outside the body. The loader is not
        # accepted there, even if a name happens to match the first parameter.
        previous = self.in_initializer
        self.in_initializer = False
        self.generic_visit_header(node)
        self.in_initializer = node is self.initializer
        node.body = [self.visit(stmt) for stmt in node.body]
        self.in_initializer = previous
        return node

    visit_AsyncFunctionDef = visit_FunctionDef

    def generic_visit_header(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        node.decorator_list = [self.visit(value) for value in node.decorator_list]
        node.args = self.visit(node.args)
        if node.returns is not None:
            node.returns = self.visit(node.returns)
        if getattr(node, "type_params", ()):
            node.type_params = [self.visit(value) for value in node.type_params]

    def visit_Lambda(self, node: ast.Lambda) -> ast.AST:
        previous = self.in_initializer
        self.in_initializer = False
        result = self.generic_visit(node)
        self.in_initializer = previous
        return result

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        previous = self.in_initializer
        self.in_initializer = False
        result = self.generic_visit(node)
        self.in_initializer = previous
        return result

    def _symbol(self, node: ast.AST) -> str | None:
        path = _path(node)
        if not path or path[0] not in self.bindings:
            return None
        kind = self.bindings[path[0]]
        rest = path[1:]
        if kind == "root" and len(rest) == 2 and rest[0] == "nn" and rest[1] in _LAYERS:
            return rest[1]
        if kind == "nn" and len(rest) == 1 and rest[0] in _LAYERS:
            return rest[0]
        if kind in _LAYERS and not rest:
            return kind
        if kind == "causal" and rest == ("from_pretrained",):
            return "from_pretrained"
        raise _error(node, f"unsupported native profile reference: {'.'.join(path)!r}")

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        symbol = self._symbol(node)
        if symbol is None:
            return self.generic_visit(node)
        if symbol == "from_pretrained" and id(node) not in self.auto_calls:
            raise _error(node, "native from_pretrained must be called directly in the initializer")
        path = _path(node)
        if self.bindings[path[0]] == "root":
            return ast.copy_location(ast.Attribute(value=ast.Name(id=path[0], ctx=ast.Load()), attr=symbol, ctx=node.ctx), node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.Name:
        if isinstance(node.ctx, ast.Load):
            self._symbol(node)
        return node

    def visit_Call(self, node: ast.Call) -> ast.Call:
        symbol = self._symbol(node.func)
        if symbol in _LAYERS:
            self._check_layer(node, symbol)
        elif symbol == "from_pretrained":
            self._check_loader(node)
            self.auto_calls.add(id(node.func))
        return self.generic_visit(node)

    @staticmethod
    def _check_layer(node: ast.Call, symbol: str) -> None:
        params = ("weight", "bias" if symbol == "Linear" else "eps")
        keywords = [item.arg for item in node.keywords]
        if (len(node.args) > 2 or any(isinstance(arg, ast.Starred) for arg in node.args)
                or any(name not in params for name in keywords) or len(set(keywords)) != len(keywords)
                or set(params[:len(node.args)]) & set(keywords)):
            raise _error(node, f"native {symbol} requires an explicit FP32 NumPy weight array, not the PyTorch constructor signature")
        weight = node.args[0] if node.args else next((item.value for item in node.keywords if item.arg == "weight"), None)
        if weight is None or isinstance(weight, (ast.Constant, ast.Tuple, ast.List, ast.Dict, ast.Set)):
            raise _error(node, f"native {symbol} requires an explicit FP32 NumPy weight array, not dimensions or literals")

    def _check_loader(self, node: ast.Call) -> None:
        positional = [] if self.initializer is None else self.initializer.args.posonlyargs + self.initializer.args.args
        if not (self.in_initializer and positional and len(node.args) == 1
                and isinstance(node.args[0], ast.Name) and node.args[0].id == positional[0].arg):
            raise _error(node, "native from_pretrained requires the initializer's verified bundle argument, not a Hub ID or filesystem path")
        keywords = [item.arg for item in node.keywords]
        if len(set(keywords)) != len(keywords) or any(name not in {"config", "key", "device"} for name in keywords):
            raise _error(node, "native from_pretrained supports config and key, plus the native device keyword")
        for item in node.keywords:
            if item.arg == "device":
                value = item.value.value if isinstance(item.value, ast.Constant) else None
                if isinstance(value, str):
                    if value in {"cpu", "cuda"}:
                        continue
                    match = _CUDA_DEVICE.fullmatch(value)
                    if match is not None and int(match[1]) <= _MAX_CUDA_INDEX:
                        continue
                raise _error(item, "native device must be a literal 'cpu', 'cuda', or 'cuda:N' with a valid index")


def rewrite_native_imports(tree: ast.Module, *, init_name: str = "build_model") -> ast.Module:
    """Return a new tree for the narrow native profile, without executing source."""
    if not isinstance(tree, ast.Module):
        raise TypeError("expected an ast.Module")
    converted = copy.deepcopy(tree)
    return _NativeProfile(converted, init_name).visit(converted)
