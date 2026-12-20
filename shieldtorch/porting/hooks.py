"""Install explicit runtime hooks in a trusted, statically scoped model script.

The converter supports distinct, undecorated, synchronous top-level functions
with one leading positional argument for a verified bundle or validated role
context, respectively. Converting source does not execute it or sandbox the
result. Deployment supplies the trusted bundle gate and system message.
"""

from __future__ import annotations

import ast
import keyword

__all__ = ["EntryPointError", "wrap_entry_points"]


class EntryPointError(ValueError):
    """The source does not satisfy the supported explicit entry-point contract."""


def _function_header(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.AST]:
    fields = [node.args, *node.decorator_list, *getattr(node, "type_params", ())]
    if node.returns is not None:
        fields.append(node.returns)
    return fields


class _ModuleBindings(ast.NodeVisitor):
    """Collect statically visible module bindings without entering local bodies."""

    def __init__(self) -> None:
        self.bindings: dict[str, list[ast.AST]] = {}
        self.has_star_import = False

    def _bind(self, name: str, node: ast.AST) -> None:
        self.bindings.setdefault(name, []).append(node)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self._bind(node.id, node)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._bind(node.name, node)
        for part in _function_header(node):
            self.visit(part)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._bind(node.name, node)
        for part in (*node.bases, *node.keywords, *node.decorator_list, *getattr(node, "type_params", ())):
            self.visit(part)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.visit(node.args)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._bind(alias.asname or alias.name.split(".", 1)[0], node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name == "*":
                self.has_star_import = True
            else:
                self._bind(alias.asname or alias.name, node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name is not None:
            self._bind(node.name, node)
        self.generic_visit(node)

    def visit_MatchAs(self, node: ast.MatchAs) -> None:
        if node.name is not None:
            self._bind(node.name, node)
        self.generic_visit(node)

    def visit_MatchStar(self, node: ast.MatchStar) -> None:
        if node.name is not None:
            self._bind(node.name, node)

    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        if node.rest is not None:
            self._bind(node.rest, node)
        self.generic_visit(node)

    def visit_comprehension(self, node: ast.comprehension) -> None:
        # The target lives in the comprehension's implicit local scope.
        self.visit(node.iter)
        for condition in node.ifs:
            self.visit(condition)


class _YieldFinder(ast.NodeVisitor):
    """Recognize generators without counting yields in nested function bodies."""

    found = False

    def visit_Yield(self, node: ast.Yield | ast.YieldFrom) -> None:
        self.found = True

    visit_YieldFrom = visit_Yield

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for part in _function_header(node):
            self.visit(part)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.visit(node.args)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for part in (*node.bases, *node.keywords, *node.decorator_list, *getattr(node, "type_params", ())):
            self.visit(part)


def _entry_point(
    tree: ast.Module, bindings: _ModuleBindings, name: str, reserved: frozenset[str]
) -> ast.FunctionDef:
    definitions = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
    ]
    if len(definitions) != 1 or bindings.bindings.get(name) != definitions:
        raise EntryPointError(f"expected exactly one unambiguous top-level definition of {name!r}")
    definition = definitions[0]
    if isinstance(definition, ast.AsyncFunctionDef):
        raise EntryPointError(f"entry point {name!r} must be synchronous")
    if definition.decorator_list:
        raise EntryPointError(f"entry point {name!r} cannot already have decorators")
    finder = _YieldFinder()
    for stmt in definition.body:
        finder.visit(stmt)
    if finder.found:
        raise EntryPointError(f"entry point {name!r} cannot be a generator")
    args = definition.args
    positional = (*args.posonlyargs, *args.args)
    if not positional:
        raise EntryPointError(f"entry point {name!r} must accept a leading positional argument")
    conflicts = reserved & {arg.arg for arg in (*positional, *args.kwonlyargs)}
    if conflicts:
        raise EntryPointError(f"entry point {name!r} declares reserved parameter(s): {', '.join(sorted(conflicts))}")
    return definition


def _runtime_alias(tree: ast.Module) -> str:
    # Include identifiers across scopes so the new module global does not
    # unexpectedly resolve one of the source's existing unbound names.
    used = {
        value
        for node in ast.walk(tree)
        for _, field in ast.iter_fields(node)
        for value in (field if isinstance(field, list) else (field,))
        if isinstance(value, str)
    }
    prefix = "_shieldtorch_runtime"
    alias = prefix
    index = 0
    while alias in used:
        index += 1
        alias = f"{prefix}_{index}"
    return alias


def _preamble_length(tree: ast.Module) -> int:
    index = 0
    if tree.body and isinstance(tree.body[0], ast.Expr):
        value = tree.body[0].value
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            index = 1
    while index < len(tree.body):
        stmt = tree.body[index]
        if not isinstance(stmt, ast.ImportFrom) or stmt.module != "__future__" or stmt.level != 0:
            break
        index += 1
    return index


def wrap_entry_points(
    tree: ast.Module, *, init_name: str = "build_model", prompt_name: str = "handle_prompt"
) -> ast.Module:
    """Decorate two explicit hooks in place, after validating both.

    The original model builder's first positional argument receives a
    VerifiedBundle; callers provide keyword `bundle_gate`. The original prompt
    function's first positional argument receives a ValidatedContext; callers
    provide `system_text` and `user_text` separately. Remaining arguments are
    forwarded unchanged. Dynamic module-global rebinding is not supported.
    """
    if not isinstance(tree, ast.Module):
        raise TypeError("tree must be ast.Module")
    if any(
        not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name)
        for name in (init_name, prompt_name)
    ):
        raise EntryPointError("entry-point names must be valid Python identifiers")
    if init_name == prompt_name:
        raise EntryPointError("initialization and prompt entry points must be distinct")

    bindings = _ModuleBindings()
    bindings.visit(tree)
    if bindings.has_star_import:
        raise EntryPointError("module-scope wildcard imports leave entry-point bindings ambiguous")
    init = _entry_point(tree, bindings, init_name, frozenset({"bundle_gate"}))
    prompt = _entry_point(
        tree, bindings, prompt_name, frozenset({"system_text", "user_text"})
    )
    alias = _runtime_alias(tree)

    for target, adapter in (
        (init, "requires_verified_bundle"),
        (prompt, "requires_validated_roles"),
    ):
        decorator = ast.Attribute(
            value=ast.Name(id=alias, ctx=ast.Load()), attr=adapter, ctx=ast.Load()
        )
        target.decorator_list.append(ast.copy_location(decorator, target))

    statement = ast.Import(names=[ast.alias(name="shieldtorch.runtime", asname=alias)])
    index = _preamble_length(tree)
    if index < len(tree.body):
        ast.copy_location(statement, tree.body[index])
    tree.body.insert(index, statement)
    return ast.fix_missing_locations(tree)
