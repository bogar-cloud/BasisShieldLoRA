"""Static Qwen2 source conversion and verified native loader dispatch."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest

from shieldtorch.bundle import BundleGate, BundleState, VerifiedBundle
from shieldtorch.porting.cli import convert_source
from shieldtorch.porting.imports import PortingError
from shieldtorch.porting.native_ast import rewrite_native_imports


def _source(loader: str, argument: str = "bundle", keywords: str = "") -> str:
    name = loader.rsplit(" as ", 1)[-1]
    return (
        f"from transformers import {loader}\n"
        "def build_model(bundle):\n"
        f"    return {name}.from_pretrained({argument}{keywords})\n"
        "def handle_prompt(context, model, input_ids):\n"
        "    return context.user_text, model.generate(input_ids, max_new_tokens=2)\n"
    )


@pytest.mark.parametrize("loader", ["AutoModelForCausalLM", "Qwen2ForCausalLM", "Qwen2ForCausalLM as Loader"])
@pytest.mark.parametrize("device", ["cpu", "cuda", "cuda:0", "cuda:17"])
def test_native_qwen_static_loader_and_generator(loader: str, device: str):
    tree = ast.parse(_source(loader, keywords=f", config='qwen2.json', device={device!r}"))
    before = ast.dump(tree)
    converted = rewrite_native_imports(tree)
    compile(ast.fix_missing_locations(converted), "<native-qwen-test>", "exec")
    generated = ast.unparse(converted)
    name = loader.rsplit(" as ", 1)[-1]
    assert f"from shieldtorch.native_model import NativeCausalLM as {name}" in generated
    assert f"{name}.from_pretrained(bundle, config='qwen2.json', device={device!r})" in generated
    assert "model.generate(input_ids, max_new_tokens=2)" in generated
    assert "from transformers import" not in generated
    assert ast.dump(tree) == before


@pytest.mark.parametrize(
    "argument,keywords,error",
    [
        ("'Qwen/Qwen2.5-1.5B'", "", "verified bundle"),
        ("bundle / 'snapshot'", "", "verified bundle"),
        ("bundle", ", device=device_selector()", "literal"),
        ("bundle", ", device=f'cuda:{0}'", "literal"),
        ("bundle", ", device='cuda:01'", "valid index"),
        ("bundle", ", device='cuda:-1'", "valid index"),
        ("bundle", ", device='cuda:2147483648'", "valid index"),
        ("bundle", ", device='mps'", "literal"),
        ("bundle", ", device=None", "literal"),
        ("bundle", ", device_map='auto'", "native device keyword"),
        ("bundle", ", trust_remote_code=True", "native device keyword"),
        ("bundle", ", **kwargs", "native device keyword"),
    ],
)
def test_native_qwen_rejects_nonlocal_or_unsupported_options(argument, keywords, error):
    tree = ast.parse(_source("Qwen2ForCausalLM", argument, keywords))
    with pytest.raises(PortingError, match=error):
        rewrite_native_imports(tree)


def test_native_qwen_converter_and_verified_dispatch(tmp_path: Path, monkeypatch):
    from shieldtorch import qwen2_config

    root = tmp_path / "bundle"
    (root / "shieldtorch").mkdir(parents=True)
    (root / "shieldtorch" / "__init__.py").write_text("# staged package marker\n", encoding="utf-8")
    (root / "weights.shield").write_bytes(b"arena placeholder; loaded only by the stub")
    graph = {"architecture": "shieldtorch-qwen2-causal-v1", "schema_version": 1}
    config = root / "native_config.json"
    config.write_text(json.dumps(graph), encoding="utf-8")

    marker = tmp_path / "executed"
    source = tmp_path / "model.py"
    source.write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
        + _source("Qwen2ForCausalLM as Loader", keywords=", config='native_config.json', device='cuda:0'"),
        encoding="utf-8",
    )
    output = root / "generated.py"
    manifest_path = root / "bundle.json"
    manifest = convert_source(source, output, root, manifest_path, native=True)
    assert not marker.exists()  # Even top-level code is not executed during conversion.
    assert {item.path for item in manifest.files} == {
        "generated.py", "native_config.json", "shieldtorch/__init__.py", "weights.shield",
    }
    for item in manifest.files:
        raw = (root / item.path).read_bytes()
        assert (item.exact_byte_size, item.sha256) == (len(raw), hashlib.sha256(raw).hexdigest())
    assert manifest_path.read_bytes() == manifest.to_bytes()

    class Stub:
        def generate(self, input_ids, *, max_new_tokens):
            return input_ids, max_new_tokens

    model = Stub()
    calls: list[VerifiedBundle] = []

    def load(bundle, document, *, key, device):
        assert isinstance(bundle, VerifiedBundle)
        assert bundle.path("native_config.json") == config
        assert document == graph and key is None and device == "cuda:0"
        calls.append(bundle)
        return model

    monkeypatch.setattr(qwen2_config, "load_qwen2", load)
    ns = {}
    exec(compile(output.read_bytes(), str(output), "exec"), ns)
    assert marker.exists()
    gate = BundleGate(root, manifest)
    assert ns["build_model"](bundle_gate=gate) is model
    assert gate.state is BundleState.READY and len(calls) == 1
    assert ns["handle_prompt"](model, [1, 2], system_text="Short answers.", user_text="Hi.") == (
        "Hi.", ([1, 2], 2),
    )
