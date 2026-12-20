"""Public Qwen2 CUDA acceptance against a verified CPU arena and causal reference."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

_REQUIRE_CUDA = os.environ.get("SHIELDTORCH_REQUIRE_CUDA") == "1"
if _REQUIRE_CUDA or os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
    import numpy as np
    from safetensors.numpy import save_file
else:
    np = pytest.importorskip("numpy")
    save_file = pytest.importorskip("safetensors.numpy").save_file

from shieldtorch.bundle import BundleGate
from shieldtorch.manifest import BundleManifest
from shieldtorch.native_model import NativeCausalLM
from shieldtorch.pack_qwen2 import pack_qwen2

try:
    _core = importlib.import_module("shieldtorch._core")
except ModuleNotFoundError as err:
    if err.name != "shieldtorch._core" or _REQUIRE_CUDA or os.environ.get("SHIELDTORCH_REQUIRE_NATIVE") == "1":
        raise
    pytest.skip("native extension is not built", allow_module_level=True)

_REPO = Path(__file__).resolve().parents[1]
# Prompts chosen for clear greedy margins on the synthetic half-weight model.
_PROMPT = np.array([[25, 14, 13, 7, 16, 18, 17]], dtype=np.int64)
_OTHER = np.array([[1, 1, 18, 1, 10]], dtype=np.int64)
_POSITIONS = 40
_VOCAB = 29


@pytest.fixture
def cuda_device() -> str:
    available = getattr(_core, "cuda_available", None)
    if not callable(available) or not available(0):
        message = "native CUDA build and visible CUDA device 0 are required"
        if _REQUIRE_CUDA:
            pytest.fail(message)
        pytest.skip(message)
    assert callable(getattr(_core, "CudaQwen2", None)), "CUDA build lacks the device-resident Qwen2 backend"
    return "cuda:0"


def _pack(
    tmp_path: Path, *, dtype: str, tied: bool, key: bytes | None = None, head_dim: int = 8,
) -> tuple[Path, Path]:
    """Two distinct layers, grouped query/KV heads, and multiple rotary pairs."""
    heads, kv = (6, 2) if head_dim == 8 else (2, 1)
    hidden, mlp = head_dim * heads, 72
    config = {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "num_hidden_layers": 2,
        "hidden_size": hidden,
        "intermediate_size": mlp,
        "num_attention_heads": heads,
        "num_key_value_heads": kv,
        "vocab_size": _VOCAB,
        "max_position_embeddings": _POSITIONS,
        "rope_theta": 2500.0,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "tie_word_embeddings": tied,
        "use_sliding_window": False,
        "eos_token_id": None,
    }
    rng = np.random.default_rng(1082)
    scale = np.sqrt(48 / hidden)
    weights: dict[str, np.ndarray] = {}

    def add(name: str, *shape: int, gain: float = 0.11, offset: float = 0.0) -> None:
        weights[name] = (offset + scale * gain * rng.standard_normal(shape)).astype(np.float32)

    add("model.embed_tokens.weight", _VOCAB, hidden, gain=0.25)
    for i in range(2):
        layer = f"model.layers.{i}"
        add(f"{layer}.input_layernorm.weight", hidden, offset=1.0)
        add(f"{layer}.post_attention_layernorm.weight", hidden, offset=1.0)
        kv_width = hidden // heads * kv
        for op, width in [("q_proj", hidden), ("k_proj", kv_width), ("v_proj", kv_width), ("o_proj", hidden)]:
            add(f"{layer}.self_attn.{op}.weight", width, hidden)
            if op != "o_proj":
                add(f"{layer}.self_attn.{op}.bias", width, gain=0.08)
        for op, shape in [("gate_proj", (mlp, hidden)), ("up_proj", (mlp, hidden)), ("down_proj", (hidden, mlp))]:
            add(f"{layer}.mlp.{op}.weight", *shape)
    add("model.norm.weight", hidden, offset=1.0)
    if not tied:
        add("lm_head.weight", _VOCAB, hidden)

    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(weights, source / "model.safetensors")
    bundle = tmp_path / "bundle"
    if key is None:
        return bundle, pack_qwen2(source, bundle, dtype=dtype)
    key_file = tmp_path / "basis.key"
    key_file.write_bytes(key)
    key_file.chmod(0o600)
    return bundle, pack_qwen2(
        source, bundle, dtype=dtype, basis_key_file=key_file,
        source_digest_hex=hashlib.sha256(b"qwen CUDA parity fixture").hexdigest(),
        linear_names=("model.layers.0.self_attn.q_proj.weight", "model.layers.1.mlp.down_proj.weight"),
    )


def _gate(root: Path, manifest: Path) -> BundleGate:
    return BundleGate(root, BundleManifest.from_bytes(manifest.read_bytes()))


def _load(root: Path, manifest: Path, device: str, *, key: bytes | None = None):
    gate = _gate(root, manifest)
    model = gate.initialize(lambda verified: NativeCausalLM.from_pretrained(verified, device=device, key=key))
    assert gate.ready and gate.payload is model
    assert model.device == device
    return model


def _forbid_host_model_ops(monkeypatch) -> None:
    def unexpected(*args, **kwargs):
        pytest.fail("CUDA Qwen2 dispatched a host or per-layer Python model operation")

    for name in (
        "Qwen2KVCache", "qwen2_rope", "qwen2_gqa", "qwen2_swiglu",
        "fused_shield_linear", "fused_shield_rmsnorm", "CudaLinear", "CudaRMSNorm",
    ):
        monkeypatch.setattr(_core, name, unexpected)


def test_qwen2_explicit_cuda_cannot_go_ready_without_requested_device(tmp_path: Path) -> None:
    root, manifest = _pack(tmp_path, dtype="float16", tied=True)
    gate = _gate(root, manifest)
    # This very high index is valid syntax but cannot be a visible device.
    with pytest.raises(RuntimeError, match=r"CUDA.*(unavailable|not built)"):
        gate.initialize(
            lambda verified: NativeCausalLM.from_pretrained(verified, device="cuda:2147483647"),
        )
    assert not gate.ready


@pytest.mark.parametrize(("dtype", "tied"), [("float16", True), ("float16", False), ("float32", False)])
def test_device_qwen2_prefill_parity_and_causal_prefix(
    tmp_path: Path, monkeypatch, cuda_device: str, dtype: str, tied: bool,
) -> None:
    root, manifest = _pack(tmp_path, dtype=dtype, tied=tied)
    cpu = _load(root, manifest, "cpu")
    full = cpu.forward(_PROMPT).logits
    other = cpu.forward(_OTHER).logits
    _forbid_host_model_ops(monkeypatch)
    cuda = _load(root, manifest, cuda_device)

    # Device kernels may round to half between operations for FP16 weights.
    atol = 2.5e-3 if dtype == "float16" else 3e-5
    rtol = 3e-3 if dtype == "float16" else 3e-5
    logits = cuda.forward(_PROMPT).logits
    assert logits.dtype == np.float32
    assert logits.shape == (1, _PROMPT.shape[1], _VOCAB)
    assert np.isfinite(logits).all()
    np.testing.assert_allclose(logits, full, atol=atol, rtol=rtol)
    np.testing.assert_allclose(cuda.forward(_OTHER).logits, other, atol=atol, rtol=rtol)
    np.testing.assert_allclose(cuda.forward(_PROMPT[:, :3]).logits, logits[:, :3], atol=atol, rtol=rtol)
    np.testing.assert_array_equal(cuda.forward(_PROMPT).logits, logits)


def _uncached_greedy(model, prompt: np.ndarray, count: int) -> np.ndarray:
    """Recompute the full causal prefix at each step with a fresh cache."""
    ids = prompt.copy()
    for _ in range(count):
        result = model.forward(ids).logits[0, -1]
        top_two = np.partition(result, -2)[-2:]
        assert abs(float(top_two[1] - top_two[0])) > 0.01, "fixture should not exercise almost-tied logits"
        token = int(np.argmax(result))
        ids = np.concatenate((ids, np.asarray([[token]], dtype=np.int64)), axis=1)
    return ids


def test_device_qwen2_decode_sessions_capacity_and_eos(tmp_path: Path, monkeypatch, cuda_device: str) -> None:
    root, manifest = _pack(tmp_path, dtype="float16", tied=False)
    cpu = _load(root, manifest, "cpu")
    length = _POSITIONS - _PROMPT.shape[1]
    expected = _uncached_greedy(cpu, _PROMPT, length)
    other_expected = _uncached_greedy(cpu, _OTHER, 5)
    first = int(expected[0, _PROMPT.shape[1]])

    _forbid_host_model_ops(monkeypatch)
    cuda = _load(root, manifest, cuda_device)
    independently_loaded = _load(root, manifest, cuda_device)

    generated = cuda.generate(_PROMPT, max_new_tokens=length, eos_token_id=None)
    assert generated.dtype == np.int64
    np.testing.assert_array_equal(generated, expected)
    np.testing.assert_array_equal(generated, _uncached_greedy(cuda, _PROMPT, length))
    np.testing.assert_array_equal(cuda.generate(_OTHER, max_new_tokens=5, eos_token_id=None), other_expected)
    np.testing.assert_array_equal(
        independently_loaded.generate(_OTHER, max_new_tokens=5, eos_token_id=None), other_expected,
    )
    np.testing.assert_array_equal(independently_loaded.generate(_PROMPT, max_new_tokens=length), expected)
    np.testing.assert_array_equal(cuda.generate(_PROMPT, max_new_tokens=length), expected)
    np.testing.assert_array_equal(cuda.generate(_PROMPT, max_new_tokens=0), _PROMPT)
    np.testing.assert_array_equal(
        cuda.generate(_PROMPT, max_new_tokens=length, eos_token_id=[first]), expected[:, :_PROMPT.shape[1] + 1],
    )
    with pytest.raises(ValueError, match="max_position_embeddings"):
        cuda.generate(_PROMPT, max_new_tokens=length + 1)
    np.testing.assert_array_equal(cuda.generate(_PROMPT, max_new_tokens=length), expected)


@pytest.mark.parametrize("head_dim", [128, 130])
def test_device_qwen2_attention_across_tiles_and_large_heads(
    tmp_path: Path, monkeypatch, cuda_device: str, head_dim: int,
) -> None:
    root, manifest = _pack(tmp_path, dtype="float32", tied=False, head_dim=head_dim)
    cpu = _load(root, manifest, "cpu")
    tokens = np.arange(35, dtype=np.int64)[None, :] % _VOCAB
    expected = cpu.forward(tokens).logits
    expected_ids = _uncached_greedy(cpu, tokens, 3)
    _forbid_host_model_ops(monkeypatch)
    cuda = _load(root, manifest, cuda_device)
    got = cuda.forward(tokens).logits
    np.testing.assert_allclose(got, expected, atol=3e-5, rtol=3e-5)
    np.testing.assert_allclose(cuda.forward(tokens[:, :31]).logits, got[:, :31], atol=3e-5, rtol=3e-5)
    np.testing.assert_array_equal(cuda.generate(tokens, max_new_tokens=3), expected_ids)


@pytest.mark.skipif(os.name == "nt", reason="the existing packing CLI requires a POSIX 0600 key file")
def test_device_qwen2_correct_key_arena_compatibility(tmp_path: Path, monkeypatch, cuda_device: str) -> None:
    key = bytes(range(32))
    root, manifest = _pack(tmp_path, dtype="float16", tied=True, key=key)
    cpu = _load(root, manifest, "cpu", key=key)
    expected = cpu.forward(_PROMPT).logits
    expected_ids = _uncached_greedy(cpu, _PROMPT, 4)
    _forbid_host_model_ops(monkeypatch)
    cuda = _load(root, manifest, cuda_device, key=key)
    np.testing.assert_allclose(cuda.forward(_PROMPT).logits, expected, atol=2.5e-3, rtol=3e-3)
    np.testing.assert_array_equal(cuda.generate(_PROMPT, max_new_tokens=4), expected_ids)


def test_device_qwen2_in_fresh_process_without_torch_or_transformers(tmp_path: Path, cuda_device: str) -> None:
    root, manifest = _pack(tmp_path, dtype="float16", tied=True)
    expected = _uncached_greedy(_load(root, manifest, "cpu"), _PROMPT, 5)
    code = """
import importlib.abc
import json
from pathlib import Path
import sys

blocked = {"torch", "transformers"}
assert not (blocked & sys.modules.keys())

class NoFrameworks(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in blocked:
            raise AssertionError(f"CUDA path tried to import {fullname}")

sys.meta_path.insert(0, NoFrameworks())
import numpy as np
from shieldtorch.bundle import BundleGate
from shieldtorch.manifest import BundleManifest
from shieldtorch.native_model import NativeCausalLM

root, manifest, device, prompt, expected = sys.argv[1:]
gate = BundleGate(Path(root), BundleManifest.from_bytes(Path(manifest).read_bytes()))
model = gate.initialize(lambda bundle: NativeCausalLM.from_pretrained(bundle, device=device))
assert gate.ready and model.device == device
ids = np.asarray(json.loads(prompt), dtype=np.int64)
np.testing.assert_array_equal(model.generate(ids, max_new_tokens=5), json.loads(expected))
assert not (blocked & sys.modules.keys())
"""
    run = subprocess.run(
        [
            sys.executable, "-B", "-c", code, str(root), str(manifest), cuda_device,
            json.dumps(_PROMPT.tolist()), json.dumps(expected.tolist()),
        ],
        cwd=_REPO, capture_output=True, text=True, timeout=60, check=False,
    )
    assert run.returncode == 0, (run.stdout, run.stderr)
