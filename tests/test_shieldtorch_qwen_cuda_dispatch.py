"""Public Qwen2 CUDA dispatch contract; runs without a physical GPU."""

from __future__ import annotations

import json

import pytest

from test_shieldtorch_qwen_roundtrip import (
    _core, _snapshot, BundleGate, BundleManifest, NativeCausalLM, np, pack_qwen2,
)


def _fake_cuda_device(monkeypatch, index):
    def forbidden(*args, **kwargs):
        pytest.fail("standalone CUDA operators cannot be used by the resident Qwen2 graph")

    monkeypatch.setattr(_core, "cuda_available", lambda selected: selected == index)
    monkeypatch.setattr(_core, "CudaLinear", forbidden, raising=False)
    monkeypatch.setattr(_core, "CudaRMSNorm", forbidden, raising=False)


def _gate(tmp_path, *, packed_basis=False):
    source, bundle = tmp_path / "source", tmp_path / "bundle"
    _snapshot(source, tied=True)
    pack_options = {}
    key = None
    if packed_basis:
        key = b"fixture basis key for verified graph dispatch"
        key_file = tmp_path / "key"
        key_file.write_bytes(key)
        key_file.chmod(0o600)
        pack_options = {
            "linear_names": ["model.layers.0.self_attn.q_proj.weight"],
            "basis_key_file": key_file,
            "source_digest_hex": "01" * 32,
        }
    manifest_path = pack_qwen2(source, bundle, dtype="float16", **pack_options)
    return (
        BundleGate(bundle, BundleManifest.from_bytes(manifest_path.read_bytes())),
        json.loads((bundle / "native_config.json").read_text(encoding="utf-8")),
        key,
    )


@pytest.mark.parametrize("packed_basis", [False, True])
def test_cuda_resident_preserves_verified_slots_and_public_arrays(tmp_path, monkeypatch, packed_basis):
    index = 2
    gate, graph, key = _gate(tmp_path, packed_basis=packed_basis)
    _fake_cuda_device(monkeypatch, index)
    calls = []

    class Backend:
        def __init__(self, config, weights, device, bases):
            assert config == graph
            assert device == index
            assert config["embedding_slot"] == config["lm_head_slot"]
            expected = {config[name] for name in ("embedding_slot", "norm_slot", "lm_head_slot")}
            for layer in config["layers"]:
                for tensor in layer.values():
                    if type(tensor) is int:
                        expected.add(tensor)
                    else:
                        expected.update(slot for slot in tensor.values() if slot is not None)
            assert set(weights) == expected
            assert all(t.dtype == np.float16 and not t.flags.writeable for t in weights.values())
            q_slot = config["layers"][0]["q_proj"]["weight_slot"]
            assert set(bases) == ({q_slot} if packed_basis else set())
            if packed_basis:
                assert isinstance(bases[q_slot], _core.InputBasis)
                assert bases[q_slot].width == config["hidden_size"]

        def forward(self, ids):
            assert ids.dtype == np.int64 and ids.shape == (2,) and ids.flags.c_contiguous
            calls.append(("forward", ids.tolist()))
            return np.zeros((ids.size, graph["vocab_size"]), dtype=np.float32)

        def generate(self, ids, budget, eos):
            assert ids.dtype == np.int64 and ids.shape == (2,) and ids.flags.c_contiguous
            calls.append(("generate", ids.tolist(), budget, eos))
            return np.array([[1, 4, 8, 5]], dtype=np.int64)

    monkeypatch.setattr(_core, "CudaQwen2", Backend, raising=False)
    model = gate.initialize(
        lambda bundle: NativeCausalLM.from_pretrained(bundle, device=f"cuda:{index}", key=key)
    )
    assert gate.ready and model is gate.payload
    assert model.device == "cuda:2"
    assert model([[1, 4]]).logits.shape == (1, 2, graph["vocab_size"])
    np.testing.assert_array_equal(
        model.generate([1, 4], max_new_tokens=2, eos_token_id=[5, 1, 5]),
        [[1, 4, 8, 5]],
    )
    np.testing.assert_array_equal(model.generate([1, 4], max_new_tokens=0), [[1, 4]])
    with pytest.raises(ValueError, match="vocabulary IDs"):
        model.generate([1, -1], max_new_tokens=1)
    assert calls == [("forward", [1, 4]), ("generate", [1, 4], 2, (1, 5))]


def test_cuda_requested_missing_resident_graph_does_not_publish_ready(tmp_path, monkeypatch):
    gate, _, _ = _gate(tmp_path)
    _fake_cuda_device(monkeypatch, 0)
    monkeypatch.delattr(_core, "CudaQwen2", raising=False)
    with pytest.raises(RuntimeError, match="Qwen2 CUDA graph was not built"):
        gate.initialize(lambda bundle: NativeCausalLM.from_pretrained(bundle, device="cuda"))
    assert not gate.ready
    assert gate.state.value == "failed"


def test_cuda_resident_keeps_logical_ids_and_passes_optional_prefill_order(tmp_path, monkeypatch):
    gate, graph, _ = _gate(tmp_path)
    _fake_cuda_device(monkeypatch, 0)
    logical = [1, 4, 8, 5]
    orders = []

    class Backend:
        def __init__(self, config, weights, device, bases):
            assert config == graph

        def _record(self, ids, order):
            np.testing.assert_array_equal(ids, logical)
            assert order.dtype == np.int64 and order.ndim == 1 and order.flags.c_contiguous
            assert sorted(order.tolist()) == list(range(len(logical)))
            orders.append(order.tolist())

        def forward(self, ids, order):
            self._record(ids, order)
            return np.zeros((ids.size, graph["vocab_size"]), dtype=np.float32)

        def generate(self, ids, budget, eos, order):
            self._record(ids, order)
            assert eos == (5,)
            return np.array([logical + [5]], dtype=np.int64)

    monkeypatch.setattr(_core, "CudaQwen2", Backend, raising=False)
    model = gate.initialize(lambda bundle: NativeCausalLM.from_pretrained(bundle, device="cuda:0"))
    assert model.vocab_size == graph["vocab_size"]
    assert model.max_position_embeddings == graph["max_position_embeddings"]
    assert model.eos_token_ids == ()
    model.forward(logical, prefill_seed=42)
    model(logical, prefill_seed=42)
    model.generate(logical, max_new_tokens=1, eos_token_id=5, prefill_seed=42)
    assert len(orders) == 3 and orders[0] == orders[1] == orders[2]
    assert orders[0] != list(range(len(logical)))


@pytest.mark.parametrize("seed", [True, -1, 2**64, 1.0, "1"])
def test_prefill_seed_does_not_coerce_non_uint64_input(tmp_path, seed):
    gate, _, _ = _gate(tmp_path)
    model = gate.initialize(NativeCausalLM.from_pretrained)
    with pytest.raises(ValueError, match="unsigned 64-bit integer"):
        model.forward([1, 4], prefill_seed=seed)
    with pytest.raises(ValueError, match="unsigned 64-bit integer"):
        model.generate([1, 4], max_new_tokens=0, prefill_seed=seed)
