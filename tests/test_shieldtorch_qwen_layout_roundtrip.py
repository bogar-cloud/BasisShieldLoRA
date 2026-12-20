"""Public Qwen2 layout parity against the independent causal FP16 arena oracle."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

if os.environ.get("SHIELDTORCH_REQUIRE_CUDA") == "1":
    # The fixture module allows an optional native install in ordinary test runs.
    # An explicitly requested CUDA QA run must instead fail at collection.
    import safetensors.numpy
    from shieldtorch import _core as _required_cuda_core  # noqa: F401

from test_shieldtorch_qwen_roundtrip import _core, _reference, _snapshot, np, save_file

from shieldtorch.bundle import BundleGate
from shieldtorch.manifest import BundleManifest
from shieldtorch.native_model import NativeCausalLM
from shieldtorch.pack_qwen2 import pack_qwen2
from shieldtorch.qwen2_engine import _prefill_order

_KEY = b"functional-only-vocab-layout-key-32B"
_SEED = 43500
# Exercise two attention tiles and both repeats and different IDs.
_PROMPT = np.array([[(3 * i * i + 5 * i + 4) % 13 for i in range(35)]], dtype=np.int64)
_STEPS = 5


@pytest.fixture(params=["cpu", "cuda:0"], ids=["cpu", "cuda"])
def device(request) -> str:
    if request.param == "cuda:0":
        available = getattr(_core, "cuda_available", None)
        if not callable(available) or not available(0):
            message = "native CUDA build and visible CUDA device 0 are required"
            if os.environ.get("SHIELDTORCH_REQUIRE_CUDA") == "1":
                pytest.fail(message)
            pytest.skip(message)
        assert callable(getattr(_core, "CudaQwen2", None))
    return request.param


def _load(root: Path, manifest: Path, device: str, *, key: bytes | None):
    gate = BundleGate(root, BundleManifest.from_bytes(manifest.read_bytes()))
    model = gate.initialize(lambda verified: NativeCausalLM.from_pretrained(verified, device=device, key=key))
    assert gate.ready and gate.payload is model
    assert model.device == device
    return model


def _prepare(tmp_path: Path, *, tied: bool, permute_vocab: bool, zero_head: bool = False):
    if permute_vocab and os.name == "nt":
        pytest.skip("fixture uses the POSIX 0600 key-file packing path")
    source = tmp_path / "source"
    cfg, weights = _snapshot(source, tied=tied)
    cfg["max_position_embeddings"] = 48
    (source / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    if zero_head:
        # Keep distinct embedding rows but tie all output logits. Greedy choice
        # must remain logical token zero, irrespective of physical argmax order.
        weights["lm_head.weight"].fill(0)
        save_file(weights, source / "model.safetensors")

    plain_root = tmp_path / "plain"
    plain_manifest = pack_qwen2(source, plain_root, dtype="float16")
    if not permute_vocab:
        instance = (plain_root, plain_manifest, None)
        return cfg, weights, instance, instance

    # Derive from the actual canonical pre-pack inventory, never the output.
    source_manifest = BundleManifest.from_root(source, ("config.json", "model.safetensors")).to_bytes()
    source_digest = hashlib.sha256(source_manifest).hexdigest()
    # Select a nontrivial test permutation without depending on the exact bytes
    # a particular Safetensors version writes for its header.
    identity = np.arange(cfg["vocab_size"])
    for suffix in range(16):
        key = _KEY + bytes([suffix])
        tau = _core._qwen2_vocab_permutation(cfg["vocab_size"], key, source_digest)
        if not np.array_equal(tau, identity) and (not zero_head or tau[0] != 0):
            break
    else:
        pytest.fail("fixture could not find a nontrivial vocabulary layout")
    key_path = tmp_path / "vocab.key"
    key_path.write_bytes(key)
    key_path.chmod(0o600)
    mapped_root = tmp_path / "mapped"
    mapped_manifest = pack_qwen2(
        source, mapped_root, dtype="float16", vocab_key_file=key_path,
        vocab_source_digest_hex=source_digest,
    )
    return cfg, weights, (plain_root, plain_manifest, None), (mapped_root, mapped_manifest, key)


def _cached_decode_oracle(cfg, weights, prompt, steps):
    # Recompute the full logical prefix, independent of the runtime KV layout.
    ids = prompt.copy()
    logits = []
    for _ in range(steps):
        row = _reference(cfg, weights, ids)[0, -1]
        logits.append(row)
        token = int(np.argmax(row))
        ids = np.concatenate((ids, np.asarray([[token]], dtype=np.int64)), axis=1)
    return ids, np.stack(logits)


@pytest.mark.parametrize("tied", [False, True], ids=["untied", "tied"])
@pytest.mark.parametrize(("vocab", "prefill"), [(True, False), (False, True), (True, True)],
                         ids=["vocab", "prefill", "both"])
def test_layout_preserves_public_logits_and_cached_decode(tmp_path, monkeypatch, device, tied, vocab, prefill):
    cfg, weights, (plain_root, plain_manifest, _), (root, manifest, key) = _prepare(
        tmp_path, tied=tied, permute_vocab=vocab,
    )
    rounded = {name: data.astype(np.float16).astype(np.float64) for name, data in weights.items()}
    plain = _load(plain_root, plain_manifest, device, key=None)
    candidate = _load(root, manifest, device, key=key) if vocab else plain
    input_ids = _PROMPT.copy()
    input_ids.flags.writeable = False
    options = {"prefill_seed": _SEED} if prefill else {}
    orders_seen = []
    if prefill:
        order = _prefill_order(input_ids.size, _SEED)
        assert np.any(order[:32] >= 32)
        assert (order == input_ids.size - 1).nonzero()[0][0] != input_ids.size - 1
        if device == "cpu":
            native_attention = _core.qwen2_gqa_positions

            def traced_attention(q, k, v, query_positions, key_positions):
                orders_seen.append((query_positions.copy(), key_positions.copy()))
                return native_attention(q, k, v, query_positions, key_positions)

            monkeypatch.setattr(_core, "qwen2_gqa_positions", traced_attention)
        else:
            def unexpected_cpu_op(*args, **kwargs):
                pytest.fail("CUDA layout unexpectedly dispatched CPU position math")

            for name in ("qwen2_rope_positions", "qwen2_gqa_positions", "Qwen2KVCache"):
                monkeypatch.setattr(_core, name, unexpected_cpu_op)

    canonical = plain.forward(input_ids).logits
    result = candidate.forward(input_ids, **options).logits
    expected = _reference(cfg, rounded, input_ids)
    assert result.dtype == np.float32
    assert result.shape == expected.shape == (1, input_ids.size, cfg["vocab_size"])
    np.testing.assert_allclose(result, canonical, atol=1e-6, rtol=2e-6)
    atol, rtol = (2.5e-3, 3e-3) if device == "cuda:0" else (2e-6, 2e-6)
    np.testing.assert_allclose(result, expected, atol=atol, rtol=rtol)
    np.testing.assert_array_equal(candidate.forward(input_ids, **options).logits, result)

    expected_tokens, expected_decode_logits = _cached_decode_oracle(cfg, rounded, input_ids, _STEPS)
    cached_logits = []
    if device == "cpu":
        native_decode = _core.qwen2_greedy_decode

        def traced_decode(ids, max_new_tokens, vocab_size, eos_ids, callback):
            def capture(tokens):
                logits = callback(tokens)
                cached_logits.append(logits.copy())
                return logits

            return native_decode(ids, max_new_tokens, vocab_size, eos_ids, capture)

        with monkeypatch.context() as trace:
            trace.setattr(_core, "qwen2_greedy_decode", traced_decode)
            actual = candidate.generate(input_ids, max_new_tokens=_STEPS, eos_token_id=None, **options)
        np.testing.assert_allclose(np.stack(cached_logits), expected_decode_logits, atol=atol, rtol=rtol)
    else:
        actual = candidate.generate(input_ids, max_new_tokens=_STEPS, eos_token_id=None, **options)
    assert actual.dtype == np.int64
    np.testing.assert_array_equal(actual, expected_tokens)
    np.testing.assert_array_equal(actual, plain.generate(input_ids, max_new_tokens=_STEPS))
    np.testing.assert_array_equal(input_ids, _PROMPT)
    np.testing.assert_array_equal(actual[:, :input_ids.size], input_ids)
    if device == "cpu" and prefill:
        assert orders_seen
        for query_positions, key_positions in orders_seen:
            np.testing.assert_array_equal(key_positions[:input_ids.size], order)
            if query_positions.size == input_ids.size:
                np.testing.assert_array_equal(query_positions, order)
            else:
                np.testing.assert_array_equal(query_positions, [key_positions.size - 1])
                np.testing.assert_array_equal(key_positions[input_ids.size:], np.arange(input_ids.size, key_positions.size))
        assert any(keys.size == input_ids.size + _STEPS - 1 for _, keys in orders_seen)


def test_combined_layout_preserves_lowest_logical_tie_and_eos(tmp_path, device):
    _, _, _, (root, manifest, key) = _prepare(tmp_path, tied=False, permute_vocab=True, zero_head=True)
    model = _load(root, manifest, device, key=key)
    prompt = _PROMPT.copy()
    expected = np.concatenate((prompt, np.asarray([[0]], dtype=np.int64)), axis=1)
    actual = model.generate(prompt, max_new_tokens=5, eos_token_id=0, prefill_seed=_SEED)
    np.testing.assert_array_equal(actual, expected)
