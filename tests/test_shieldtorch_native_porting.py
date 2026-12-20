"""End-to-end acceptance of the explicit native AST and bundle workflow."""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from shieldtorch.arena import ArenaManifest
from shieldtorch.manifest import BundleManifest


try:
    core = importlib.import_module("shieldtorch._core")
except ModuleNotFoundError as err:
    if err.name != "shieldtorch._core" or os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
        raise
    pytest.skip("native extension is not built", allow_module_level=True)


_REPO = Path(__file__).resolve().parents[1]
_SOURCE = textwrap.dedent(
    '''\
    """A local model with explicit application entry points."""
    from pathlib import Path
    from transformers import AutoModelForCausalLM

    Path(__file__).with_suffix(".imported").write_text("imported", encoding="utf-8")

    def build_model(bundle):
        return AutoModelForCausalLM.from_pretrained(bundle, config="native_config.json")

    def handle_prompt(context, model, input_ids):
        return context.user_text, model.generate(input_ids, max_new_tokens=3)
    '''
)


def _stage_bundle(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    root = tmp_path / "bundle"
    runtime = root / "shieldtorch"
    runtime.mkdir(parents=True)
    # Staged inventory only: execution imports the tested wheel/package, not
    # this directory. The arena, in contrast, is actually read by the model.
    (runtime / "__init__.py").write_bytes(b"# staged runtime fixture\n")
    arrays = [
        np.array([[1, 0], [0, 2], [1, 1]], dtype=np.float32),
        np.array([1, 1], dtype=np.float32),
        np.array([[0, 0], [2, 0], [0, 2]], dtype=np.float32),
    ]
    arena = root / "weights.shield"
    entries = core.write_shield_arena(arena, arrays)
    data = arena.read_bytes()
    assert data == b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    index = ArenaManifest.from_native_entries(
        arena.name, len(data), hashlib.sha256(data).hexdigest(), entries,
    )
    (root / "arena.json").write_bytes(index.to_bytes())
    config = {
        "schema_version": 1,
        "architecture": "shieldtorch-linear-causal-v1",
        "arena_manifest": "arena.json",
        "embedding_slot": 0,
        "layers": [
            {"op": "rmsnorm", "weight_slot": 1, "eps": 1e-5},
            {"op": "linear", "weight_slot": 2, "bias_slot": None},
        ],
    }
    (root / "native_config.json").write_text(json.dumps(config), encoding="utf-8")
    source = tmp_path / "source.py"
    source.write_text(_SOURCE, encoding="utf-8")
    return root, source, root / "generated.py", root / "bundle.json"


def _convert(root: Path, source: Path, output: Path, manifest: Path):
    return subprocess.run(
        [
            sys.executable, "-B", str(_REPO / "scripts" / "port_to_shieldtorch.py"),
            str(source), "--native", "--output", str(output),
            "--bundle-root", str(root), "--manifest", str(manifest),
        ],
        cwd=_REPO,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_native_cli_executes_a_checked_bundle_with_torch_and_hf_blocked(tmp_path: Path):
    root, source, output, manifest_path = _stage_bundle(tmp_path)
    converted = _convert(root, source, output, manifest_path)
    assert converted.returncode == 0, (converted.stdout, converted.stderr)
    assert not source.with_suffix(".imported").exists()
    assert not output.with_suffix(".imported").exists()
    tree = ast.parse(output.read_text(encoding="utf-8"))
    compile(tree, str(output), "exec")
    imports = [
        node.module if isinstance(node, ast.ImportFrom) else alias.name
        for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    ]
    assert "shieldtorch.native_model" in imports
    assert all(
        name is None or name.split(".", 1)[0] not in {"torch", "transformers"}
        for name in imports
    )

    manifest = BundleManifest.from_bytes(manifest_path.read_bytes())
    expected_members = {
        "arena.json", "generated.py", "native_config.json",
        "shieldtorch/__init__.py", "weights.shield",
    }
    assert {entry.path for entry in manifest.files} == expected_members
    for entry in manifest.files:
        contents = (root / entry.path).read_bytes()
        assert entry.exact_byte_size == len(contents)
        assert entry.sha256 == hashlib.sha256(contents).hexdigest()

    # This subprocess starts clean, so the import blocker covers the converted
    # module and each runtime dependency rather than merely the visible AST.
    code = textwrap.dedent(
        """\
        import importlib.abc
        import importlib.util
        from pathlib import Path
        import sys

        class NoTorchOrTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".", 1)[0] in {"torch", "transformers"}:
                    raise AssertionError(f"native path tried to import {fullname}")

        sys.meta_path.insert(0, NoTorchOrTransformers())
        import numpy as np
        from shieldtorch.bundle import BundleGate, BundleState
        from shieldtorch.manifest import BundleManifest
        from shieldtorch.neurosymbolic import RoleBoundaryError

        root = Path(sys.argv[1])
        manifest = BundleManifest.from_bytes((root / "bundle.json").read_bytes())
        spec = importlib.util.spec_from_file_location("converted_native", root / "generated.py")
        generated = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(generated)
        gate = BundleGate(root, manifest)
        model = generated.build_model(bundle_gate=gate)
        assert gate.state is BundleState.READY and gate.payload is model
        ids = np.array([[0]], dtype=np.int64)
        text, output = generated.handle_prompt(
            model, ids, system_text="Reply briefly.", user_text="Hello."
        )
        assert text == "Hello."
        np.testing.assert_array_equal(output, [[0, 1, 2, 1]])
        try:
            generated.handle_prompt(model, ids, system_text="Reply briefly.", user_text=None)
        except RoleBoundaryError:
            pass
        else:
            raise AssertionError("invalid input unexpectedly reached the prompt handler")
        assert "torch" not in sys.modules and "transformers" not in sys.modules
        """
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code, str(root)], cwd=_REPO,
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert output.with_suffix(".imported").read_text(encoding="utf-8") == "imported"


@pytest.mark.parametrize(
    "operator", ["fused_shield_linear", "fused_shield_rmsnorm", "load_shield_arena"],
)
def test_vanilla_torch_does_not_expose_the_native_operators(operator: str):
    import torch

    assert callable(getattr(core, operator))
    with pytest.raises(AttributeError):
        getattr(torch, operator)
