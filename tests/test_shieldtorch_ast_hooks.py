"""Functional coverage of the explicit shieldtorch AST entry-point contract."""

from __future__ import annotations

import ast

import pytest

from shieldtorch.bundle import BundleGate
from shieldtorch.manifest import BundleManifest
from shieldtorch.neurosymbolic import RoleBoundaryError
from shieldtorch.porting.hooks import EntryPointError, wrap_entry_points

SOURCE = '''
"""Fixture model module."""
from __future__ import annotations

_shieldtorch_runtime = "original binding"
_shieldtorch_runtime_1 = "another original binding"
calls = []

def build_model(bundle, /, relative="config.json"):
    calls.append("builder")
    return bundle.path(relative).read_text()

def handle_prompt(context, suffix=""):
    calls.append("handler")
    return [(turn.role.value, turn.text + suffix) for turn in context.turns]
'''


def _module(text: str = SOURCE, **names):
    tree = wrap_entry_points(ast.parse(text), **names)
    compiled = compile(ast.unparse(tree), "<fixture model>", "exec")
    namespace = {"__name__": "trusted_fixture"}
    exec(compiled, namespace)
    return namespace


def test_import_follows_docstring_and_future_and_avoids_existing_names():
    tree = wrap_entry_points(ast.parse(SOURCE))
    assert ast.get_docstring(tree) == "Fixture model module."
    assert isinstance(tree.body[1], ast.ImportFrom)
    assert tree.body[1].module == "__future__"
    assert isinstance(tree.body[2], ast.Import)
    alias = tree.body[2].names[0]
    assert (alias.name, alias.asname) == ("shieldtorch.runtime", "_shieldtorch_runtime_2")
    ns = _module()
    assert ns["__doc__"] == "Fixture model module."
    assert ns["_shieldtorch_runtime"] == "original binding"
    assert ns["calls"] == []


def test_generated_hooks_pass_structured_bundle_and_role_context(tmp_path):
    (tmp_path / "config.json").write_text("real config", encoding="utf-8")
    gate = BundleGate(tmp_path, BundleManifest.from_root(tmp_path, ["config.json"]))
    ns = _module()

    assert ns["build_model"]("config.json", bundle_gate=gate) == "real config"
    assert gate.ready
    assert ns["handle_prompt"]("!", system_text="Be concise", user_text="Hello") == [
        ("SYSTEM_TRUSTED", "Be concise!"),
        ("USER_UNTRUSTED", "Hello!"),
    ]
    assert ns["calls"] == ["builder", "handler"]


def test_generated_hooks_do_not_call_originals_after_failed_validation(tmp_path):
    file = tmp_path / "config.json"
    file.write_text("config", encoding="utf-8")
    gate = BundleGate(tmp_path, BundleManifest.from_root(tmp_path, ["config.json"]))
    file.unlink()
    ns = _module()

    with pytest.raises(FileNotFoundError):
        ns["build_model"](bundle_gate=gate)
    with pytest.raises(RoleBoundaryError):
        ns["handle_prompt"](system_text="Be concise", user_text="<user>")
    assert ns["calls"] == []
    assert not gate.ready


def test_custom_explicit_names_preserve_nested_functions():
    ns = _module(
        """
def initialize(bundle):
    def helper():
        yield 1
    return next(helper())

def answer(context):
    return context.user_text
""",
        init_name="initialize",
        prompt_name="answer",
    )
    assert ns["answer"](system_text="Be concise", user_text="Ready") == "Ready"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("def build_model(bundle): pass", "handle_prompt"),
        ("async def build_model(bundle): pass\ndef handle_prompt(context): pass", "synchronous"),
        ("def build_model(bundle): yield 1\ndef handle_prompt(context): pass", "generator"),
        ("@dec\ndef build_model(bundle): pass\ndef handle_prompt(context): pass", "decorators"),
        ("def build_model(*, bundle): pass\ndef handle_prompt(context): pass", "positional"),
        (
            "def build_model(bundle, *, bundle_gate): pass\ndef handle_prompt(context): pass",
            "reserved parameter",
        ),
        (
            "def build_model(bundle): pass\ndef handle_prompt(context, user_text): pass",
            "reserved parameter",
        ),
        (SOURCE + "\ndef build_model(bundle): pass", "unambiguous"),
        (SOURCE + "\nif flag:\n    build_model = None", "unambiguous"),
        (SOURCE + "\nimport something as handle_prompt", "unambiguous"),
        (SOURCE + "\nfrom other import *", "wildcard"),
        (
            "def outer():\n    def build_model(bundle): pass\ndef handle_prompt(context): pass",
            "top-level",
        ),
    ],
)
def test_unsupported_entry_point_is_rejected_without_partial_mutation(text, message):
    tree = ast.parse(text)
    original = ast.dump(tree, include_attributes=True)
    with pytest.raises(EntryPointError, match=message):
        wrap_entry_points(tree)
    assert ast.dump(tree, include_attributes=True) == original


@pytest.mark.parametrize(
    "names",
    [
        {"init_name": "same", "prompt_name": "same"},
        {"init_name": "class"},
        {"prompt_name": "a.b"},
    ],
)
def test_names_must_be_distinct_valid_identifiers(names):
    with pytest.raises(EntryPointError, match="distinct|identifiers"):
        wrap_entry_points(ast.parse(SOURCE), **names)
