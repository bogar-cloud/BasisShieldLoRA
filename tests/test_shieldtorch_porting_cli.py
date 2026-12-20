"""Functional acceptance of the AST converter through its public entry points."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
import textwrap
from types import ModuleType

import pytest
import torch

from shieldtorch.bundle import BundleGate, BundleState
from shieldtorch.manifest import BundleManifest
from shieldtorch.neurosymbolic import ContextRole, RoleBoundaryError


_REPO = Path(__file__).resolve().parents[1]
_MODEL_SOURCE = textwrap.dedent(
    '''\
    """Ordinary fixture model with explicit application entry points."""
    from __future__ import annotations

    from pathlib import Path
    import torch
    import torch.nn as nn
    from torch.nn import functional as F

    Path(__file__).with_suffix('.imported').write_text('imported', encoding='utf-8')
    calls = []

    def build_model(bundle):
        calls.append('build')
        assert bundle.path('config.json').read_text(encoding='utf-8') == '{"kind":"fixture"}\\n'
        layer = nn.Linear(2, 1)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([[2.0, 3.0]]))
            layer.bias.fill_(1.0)
        return layer

    def handle_prompt(context):
        calls.append('prompt')
        return ((context.turns[0].role, context.system_text),
                (context.turns[1].role, context.user_text))
    '''
)


@dataclass(frozen=True)
class _Inputs:
    source: Path
    root: Path
    output: Path
    manifest: Path


@pytest.fixture
def inputs(tmp_path: Path) -> _Inputs:
    root = tmp_path / "bundle"
    package = root / "shieldtorch"
    package.mkdir(parents=True)
    # This subtree is present for inventory, not on sys.path for execution.
    (package / "__init__.py").write_bytes(b"# staged runtime module\n")
    (package / "helper.py").write_bytes(b"# another required runtime module\n")
    (root / "config.json").write_bytes(b'{"kind":"fixture"}\n')
    (root / "model.safetensors").write_bytes(b"\x00fixture weights\x00\xff\n")
    source = tmp_path / "original.py"
    source.write_text(_MODEL_SOURCE, encoding="utf-8")
    return _Inputs(source, root, root / "generated.py", root / "manifest.json")


def _invoke(inputs: _Inputs, *, script: bool = False) -> subprocess.CompletedProcess[str]:
    command = [str(_REPO / "scripts" / "port_to_shieldtorch.py")] if script else [
        "-m", "shieldtorch.porting.cli"
    ]
    return subprocess.run(
        [
            sys.executable,
            "-B",
            *command,
            str(inputs.source),
            "--output", str(inputs.output),
            "--bundle-root", str(inputs.root),
            "--manifest", str(inputs.manifest),
        ],
        cwd=_REPO,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _convert(inputs: _Inputs, *, script: bool = False) -> BundleManifest:
    proc = _invoke(inputs, script=script)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert not inputs.source.with_suffix(".imported").exists()
    assert not inputs.output.with_suffix(".imported").exists()
    return BundleManifest.from_bytes(inputs.manifest.read_bytes())


def _load(path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("_shieldtorch_converted_fixture", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("script", [False, True], ids=["module", "script"])
def test_cli_generates_exact_manifest_and_runs_converted_model(
    inputs: _Inputs, monkeypatch: pytest.MonkeyPatch, script: bool
) -> None:
    manifest = _convert(inputs, script=script)
    data = json.loads(inputs.manifest.read_bytes())
    expected_paths = {
        "config.json", "generated.py", "model.safetensors",
        "shieldtorch/__init__.py", "shieldtorch/helper.py",
    }
    assert {entry["path"] for entry in data["files"]} == expected_paths
    for entry in data["files"]:
        content = (inputs.root / entry["path"]).read_bytes()
        assert entry["exact_byte_size"] == len(content)
        assert entry["sha256"] == hashlib.sha256(content).hexdigest()
    assert manifest.to_bytes() == inputs.manifest.read_bytes()
    manifest.verify(inputs.root, required_paths=sorted(expected_paths))

    tree = ast.parse(inputs.output.read_text(encoding="utf-8"), filename=str(inputs.output))
    compile(tree, str(inputs.output), "exec")
    module = _load(inputs.output, monkeypatch)
    assert inputs.output.with_suffix(".imported").read_text(encoding="utf-8") == "imported"
    assert module.nn.Linear is torch.nn.Linear
    assert module.F.linear is torch.nn.functional.linear
    assert module.calls == []

    gate = BundleGate(inputs.root, manifest)
    layer = module.build_model(bundle_gate=gate)
    assert gate.state is BundleState.READY and gate.ready and gate.payload is layer
    with torch.inference_mode():
        expected = torch.tensor([[14.0]])
        assert torch.equal(layer(torch.tensor([[2.0, 3.0]])), expected)
    assert module.handle_prompt(system_text="Reply briefly.", user_text="Привет!") == (
        (ContextRole.SYSTEM_TRUSTED, "Reply briefly."),
        (ContextRole.USER_UNTRUSTED, "Привет!"),
    )
    assert module.calls == ["build", "prompt"]


def test_converted_hooks_do_not_run_callbacks_for_ordinary_validation_errors(
    inputs: _Inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _convert(inputs)
    module = _load(inputs.output, monkeypatch)
    (inputs.root / "model.safetensors").unlink()
    gate = BundleGate(inputs.root, manifest)
    with pytest.raises(FileNotFoundError):
        module.build_model(bundle_gate=gate)
    assert gate.state is BundleState.FAILED and not gate.ready
    with pytest.raises(RoleBoundaryError):
        module.handle_prompt(system_text="Reply briefly.", user_text=42)
    assert module.calls == []


@pytest.mark.parametrize("occupied", ["output", "manifest"])
def test_cli_does_not_replace_an_existing_output(inputs: _Inputs, occupied: str) -> None:
    existing = getattr(inputs, occupied)
    existing.write_bytes(b"existing fixture data\n")
    proc = _invoke(inputs)
    assert proc.returncode == 2, (proc.stdout, proc.stderr)
    assert existing.read_bytes() == b"existing fixture data\n"
    other = inputs.manifest if occupied == "output" else inputs.output
    assert not other.exists()
    assert not inputs.source.with_suffix(".imported").exists()
