"""End-to-end Qwen2 parity against an independent, uncached NumPy oracle."""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

if os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
    import numpy as np
    from safetensors.numpy import save_file
else:
    np = pytest.importorskip("numpy")
    save_file = pytest.importorskip("safetensors.numpy").save_file

from shieldtorch.arena import ArenaManifest
from shieldtorch.bundle import BundleGate
from shieldtorch.manifest import BundleManifest
from shieldtorch.native_model import NativeCausalLM
from shieldtorch.pack_qwen2 import pack_qwen2

try:
    _core = importlib.import_module("shieldtorch._core")
except ModuleNotFoundError as err:
    if err.name != "shieldtorch._core" or os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
        raise
    pytest.skip("native extension is not built", allow_module_level=True)

_REPO = Path(__file__).resolve().parents[1]
_PROMPT = np.array([[1, 4, 9, 2]], dtype=np.int64)
_NEW_TOKENS = 4


def _snapshot(root: Path, *, tied: bool) -> tuple[dict, dict[str, np.ndarray]]:
    # This fixture uses two non-identical blocks, Q/KV ratio 2, and head dimension
    # 4 so both rotary frequencies, rotary pairs, and KV-head groups matter.
    config = {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "num_hidden_layers": 2,
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 13,
        "max_position_embeddings": 32,
        "rope_theta": 2500.0,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "tie_word_embeddings": tied,
        "use_sliding_window": False,
        "eos_token_id": None,
    }
    rng = np.random.default_rng(814)
    weights: dict[str, np.ndarray] = {}

    def add(name: str, *shape: int, gain: float = 0.2, offset: float = 0.0) -> None:
        weights[name] = (offset + gain * rng.standard_normal(shape)).astype(np.float32)

    add("model.embed_tokens.weight", 13, 16, gain=0.3)
    for i in range(2):
        layer = f"model.layers.{i}"
        add(f"{layer}.input_layernorm.weight", 16, gain=0.1, offset=1.0)
        add(f"{layer}.post_attention_layernorm.weight", 16, gain=0.1, offset=1.0)
        for name, width in [("q_proj", 16), ("k_proj", 8), ("v_proj", 8), ("o_proj", 16)]:
            add(f"{layer}.self_attn.{name}.weight", width, 16)
            if name != "o_proj":
                add(f"{layer}.self_attn.{name}.bias", width, gain=0.08)
        for name, dims in [("gate_proj", (24, 16)), ("up_proj", (24, 16)), ("down_proj", (16, 24))]:
            add(f"{layer}.mlp.{name}.weight", *dims)
    add("model.norm.weight", 16, gain=0.1, offset=1.0)
    if not tied:
        add("lm_head.weight", 13, 16)
    root.mkdir()
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(weights, root / "model.safetensors")
    return config, weights


def _reference(cfg: dict, weights: dict[str, np.ndarray], input_ids: np.ndarray) -> np.ndarray:
    """Full causal forward, without using runtime ops, transforms, or a cache."""
    ids = input_ids[0]
    state = weights["model.embed_tokens.weight"][ids].copy()
    query_heads, kv_heads = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    head_size = cfg["hidden_size"] // query_heads
    pos = np.arange(ids.size)
    phase = pos[:, None] * cfg["rope_theta"] ** (-np.arange(0, head_size, 2) / head_size)
    cos, sin = np.cos(phase)[:, None], np.sin(phase)[:, None]

    def project(source: np.ndarray, name: str) -> np.ndarray:
        out = source @ weights[f"{name}.weight"].T
        bias = weights.get(f"{name}.bias")
        return out if bias is None else out + bias

    def norm(source: np.ndarray, name: str) -> np.ndarray:
        return (source * weights[f"{name}.weight"]) / np.sqrt(
            np.mean(source**2, axis=-1, keepdims=True) + cfg["rms_norm_eps"]
        )

    def rotary(source: np.ndarray) -> np.ndarray:
        lo, hi = np.split(source, 2, axis=-1)
        return np.concatenate([cos * lo - sin * hi, cos * hi + sin * lo], axis=-1)

    for i in range(cfg["num_hidden_layers"]):
        layer = f"model.layers.{i}"
        attn, mlp = f"{layer}.self_attn", f"{layer}.mlp"
        normalized = norm(state, f"{layer}.input_layernorm")
        q = rotary(project(normalized, f"{attn}.q_proj").reshape(-1, query_heads, head_size))
        k = rotary(project(normalized, f"{attn}.k_proj").reshape(-1, kv_heads, head_size))
        v = project(normalized, f"{attn}.v_proj").reshape(-1, kv_heads, head_size)
        k, v = (np.repeat(x, query_heads // kv_heads, axis=1) for x in (k, v))
        scores = np.einsum("thd,shd->hts", q, k) / np.sqrt(head_size)
        scores = np.where(pos[None, :] <= pos[:, None], scores, -np.inf)
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        mixed = np.einsum("hts,shd->thd", probs, v).reshape(-1, cfg["hidden_size"])
        state += project(mixed, f"{attn}.o_proj")
        normalized = norm(state, f"{layer}.post_attention_layernorm")
        gate = project(normalized, f"{mlp}.gate_proj")
        silu = gate / (1.0 + np.exp(-gate))
        state += project(silu * project(normalized, f"{mlp}.up_proj"), f"{mlp}.down_proj")

    head = "model.embed_tokens" if cfg["tie_word_embeddings"] else "lm_head"
    return project(norm(state, "model.norm"), head)[None]


def _fixture(tmp_path: Path, *, tied: bool):
    cfg, weights = _snapshot(tmp_path / "source", tied=tied)
    root = tmp_path / "bundle"
    manifest_path = pack_qwen2(tmp_path / "source", root, dtype="float16")
    # Compare against FP16 storage precision, not the original FP32 values.
    rounded = {name: data.astype(np.float16).astype(np.float64) for name, data in weights.items()}
    return root, manifest_path, cfg, rounded


def _load(root: Path, manifest_path: Path):
    gate = BundleGate(root, BundleManifest.from_bytes(manifest_path.read_bytes()))
    model = gate.initialize(NativeCausalLM.from_pretrained)
    assert gate.ready and gate.payload is model
    return model


def _greedy_reference(cfg, weights):
    ids = _PROMPT.copy()
    steps = []
    for _ in range(_NEW_TOKENS):
        next_logits = _reference(cfg, weights, ids)[0, -1]
        steps.append(next_logits)
        ids = np.concatenate((ids, np.array([[np.argmax(next_logits)]], dtype=np.int64)), axis=1)
    return ids, np.stack(steps)


@pytest.mark.parametrize("tied", [False, True])
def test_fp16_qwen2_roundtrip_and_real_cached_decode(tmp_path, monkeypatch, tied):
    root, manifest_path, cfg, weights = _fixture(tmp_path, tied=tied)
    native_config = json.loads((root / "native_config.json").read_bytes())
    arena = ArenaManifest.from_bytes((root / native_config["arena_manifest"]).read_bytes())
    assert native_config["architecture"] == "shieldtorch-qwen2-causal-v1"
    assert (native_config["embedding_slot"] == native_config["lm_head_slot"]) is tied
    assert (root / "weights.shield").stat().st_size == arena.exact_byte_size
    assert len(arena.tensors) == len(weights)
    assert all(entry.dtype == "float16" for entry in arena.tensors)

    model = _load(root, manifest_path)
    forward = model.forward(_PROMPT).logits
    assert forward.dtype == np.float32
    assert forward.shape == (1, _PROMPT.shape[1], cfg["vocab_size"])
    np.testing.assert_allclose(forward, _reference(cfg, weights, _PROMPT), rtol=3e-5, atol=6e-6)
    np.testing.assert_array_equal(model.forward(_PROMPT).logits, forward)

    cached_steps = []
    attention_calls = []
    original_decode, original_attention = _core.qwen2_greedy_decode, _core.qwen2_gqa

    def observe_last_logits(ids, max_new_tokens, vocab_size, eos_ids, logits_for_step):
        def observe(tokens):
            logits = logits_for_step(tokens)
            cached_steps.append(logits.copy())
            return logits
        return original_decode(ids, max_new_tokens, vocab_size, eos_ids, observe)

    def observe_attention(q, k, v, position_start):
        attention_calls.append((q.shape[0], k.shape[0], position_start))
        return original_attention(q, k, v, position_start)

    # Keep the real decoding loop and math; record exactly the logits it sees.
    monkeypatch.setattr(_core, "qwen2_greedy_decode", observe_last_logits)
    monkeypatch.setattr(_core, "qwen2_gqa", observe_attention)
    expected_ids, expected_steps = _greedy_reference(cfg, weights)
    np.testing.assert_array_equal(model.generate(_PROMPT, max_new_tokens=_NEW_TOKENS), expected_ids)
    np.testing.assert_allclose(np.stack(cached_steps), expected_steps, rtol=3e-5, atol=6e-6)

    prompt_tokens = _PROMPT.shape[1]
    expected_calls = [(prompt_tokens, prompt_tokens, 0)] * cfg["num_hidden_layers"]
    for i in range(_NEW_TOKENS - 1):
        expected_calls += [(1, prompt_tokens + i + 1, prompt_tokens + i)] * cfg["num_hidden_layers"]
    assert attention_calls == expected_calls
    first_steps = np.stack(cached_steps)
    cached_steps.clear()
    attention_calls.clear()
    np.testing.assert_array_equal(model.generate(_PROMPT, max_new_tokens=_NEW_TOKENS), expected_ids)
    np.testing.assert_array_equal(np.stack(cached_steps), first_steps)
    assert attention_calls == expected_calls


def test_converted_qwen2_bundle_generates_with_torch_and_transformers_blocked(tmp_path: Path):
    root, _, cfg, weights = _fixture(tmp_path, tied=False)
    expected_ids, _ = _greedy_reference(cfg, weights)
    # The converter's staged package inventory is distinct from the installed
    # native package used by the subprocess.
    package = root / "shieldtorch"
    package.mkdir(exist_ok=True)
    marker = package / "__init__.py"
    if not marker.exists():
        marker.write_text("# staged package marker\n", encoding="utf-8")
    source = tmp_path / "source.py"
    source.write_text(
        "from transformers import Qwen2ForCausalLM\n"
        "def build_model(bundle):\n"
        "    return Qwen2ForCausalLM.from_pretrained(bundle, config='native_config.json', device='cpu')\n"
        "def handle_prompt(context, model, input_ids):\n"
        f"    return context.user_text, model.generate(input_ids, max_new_tokens={_NEW_TOKENS})\n",
        encoding="utf-8",
    )
    manifest_path = root / "converted_bundle.json"
    output = root / "generated.py"
    result = subprocess.run(
        [
            sys.executable, "-B", str(_REPO / "scripts" / "port_to_shieldtorch.py"),
            str(source), "--native", "--output", str(output),
            "--bundle-root", str(root), "--manifest", str(manifest_path),
        ],
        cwd=_REPO, capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    members = {member.path for member in BundleManifest.from_bytes(manifest_path.read_bytes()).files}
    assert {"arena.json", "weights.shield", "native_config.json", "generated.py"} <= members

    code = """
import importlib.abc
import importlib.util
import json
from pathlib import Path
import sys

blocked = {"torch", "transformers"}
assert not (blocked & sys.modules.keys())

class NoFrameworks(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in blocked:
            raise AssertionError(f"native path tried to import {fullname}")

sys.meta_path.insert(0, NoFrameworks())
import numpy as np
from shieldtorch.bundle import BundleGate
from shieldtorch.manifest import BundleManifest

path, manifest_path, prompt, expected = sys.argv[1:]
script = Path(path)
spec = importlib.util.spec_from_file_location("converted_qwen2", script)
converted = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converted)
gate = BundleGate(script.parent, BundleManifest.from_bytes(Path(manifest_path).read_bytes()))
model = converted.build_model(bundle_gate=gate)
assert gate.ready and gate.payload is model
text, ids = converted.handle_prompt(
    model, np.array(json.loads(prompt), dtype=np.int64),
    system_text="Reply briefly.", user_text="Hello."
)
assert text == "Hello."
np.testing.assert_array_equal(ids, json.loads(expected))
assert not (blocked & sys.modules.keys())
"""
    result = subprocess.run(
        [
            sys.executable, "-B", "-c", code, str(output), str(manifest_path),
            json.dumps(_PROMPT.tolist()), json.dumps(expected_ids.tolist()),
        ],
        cwd=_REPO, capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
