"""Functional checks for the verified native Qwen2 graph loader."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from shieldtorch import qwen2_config
from shieldtorch.arena import ArenaManifest, ArenaTensor
from shieldtorch.bundle import BundleGate, BundleState
from shieldtorch.manifest import BundleManifest
from shieldtorch.native_model import NativeCausalLM, NativeModelConfigError
from shieldtorch.qwen2_config import (
    QWEN2_PROFILE, QWEN2_VOCAB_LAYOUT, parse_qwen2_config, validate_qwen2_arena,
)


def _graph():
    shapes = [(7, 8), (8,), (7, 8)]
    layers = []
    for _ in range(2):
        layer = {"input_norm": len(shapes), "post_attention_norm": len(shapes) + 1}
        shapes.extend([(8,), (8,)])
        for name, shape, biased in (
            ("q_proj", (8, 8), True), ("k_proj", (4, 8), True),
            ("v_proj", (4, 8), True), ("o_proj", (8, 8), False),
            ("gate_proj", (12, 8), False), ("up_proj", (12, 8), False),
            ("down_proj", (8, 12), False),
        ):
            layer[name] = {"weight_slot": len(shapes), "bias_slot": len(shapes) + 1 if biased else None}
            shapes.append(shape)
            if biased:
                shapes.append((shape[0],))
        layers.append(layer)
    return {
        "schema_version": 1, "architecture": QWEN2_PROFILE, "arena_manifest": "model/arena.json",
        "vocab_size": 7, "hidden_size": 8, "intermediate_size": 12, "num_attention_heads": 4,
        "num_key_value_heads": 2, "max_position_embeddings": 32, "rope_theta": 1_000_000,
        "rms_norm_eps": 1e-6, "embedding_slot": 0, "norm_slot": 1, "lm_head_slot": 2,
        "layers": layers,
    }, shapes


def _index(shapes, *, bases=()):
    entries = []
    offset = 0
    for slot, shape in enumerate(shapes):
        size = 2 * math.prod(shape)
        entries.append(ArenaTensor(slot, offset, size, shape, "float16", "cayley-v1" if slot in bases else "none"))
        offset += size
    return ArenaManifest("weights.shield", offset, "1" * 64, "2" * 64 if bases else None, tuple(entries))


@pytest.mark.parametrize("eos", [None, 0, [0, 3]])
def test_qwen_schema_round_trip(eos):
    graph, shapes = _graph()
    graph["eos_token_id"] = eos
    config = parse_qwen2_config(json.dumps(graph).encode())
    assert config == graph
    assert config is not graph
    assert type(config["rope_theta"]) is float
    validate_qwen2_arena(config, _index(shapes, bases=(graph["lm_head_slot"],)))


def _layout():
    return {
        "algorithm": QWEN2_VOCAB_LAYOUT,
        "source_manifest_sha256": "1a" * 32,
        "key_tag": "2b" * 32,
    }


def test_qwen_schema_keeps_a_private_copy_of_vocab_layout():
    graph, _ = _graph()
    graph["vocab_layout"] = _layout()
    config = qwen2_config.validate_qwen2_config(graph)
    assert config["vocab_layout"] == graph["vocab_layout"]
    assert config["vocab_layout"] is not graph["vocab_layout"]


@pytest.mark.parametrize(
    "value",
    [None, [], {}, {**_layout(), "algorithm": "unspecified"}, {**_layout(), "extra": False},
     {**_layout(), "source_manifest_sha256": "A1" * 32}, {**_layout(), "key_tag": "0" * 63},
     {**_layout(), "key_tag": 13}],
)
def test_qwen_schema_rejects_malformed_vocab_layout(value):
    graph, _ = _graph()
    graph["vocab_layout"] = value
    with pytest.raises(NativeModelConfigError, match="vocab_layout"):
        parse_qwen2_config(json.dumps(graph).encode())


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("schema_version", True, "schema_version"),
        ("hidden_size", 12, "even head dimension"),
        ("num_key_value_heads", 3, "divisible"),
        ("max_position_embeddings", 0, "max_position_embeddings"),
        ("num_attention_heads", True, "num_attention_heads"),
        ("rms_norm_eps", 0, "rms_norm_eps"),
        ("rope_theta", float("inf"), "nonfinite"),
        ("arena_manifest", "../arena.json", "relative JSON member"),
        ("arena_manifest", "model//arena.json", "relative JSON member"),
        ("eos_token_id", [6, 6], "eos_token_id"),
        ("eos_token_id", 7, "eos_token_id"),
        ("eos_token_id", True, "eos_token_id"),
        ("extra", True, "fields"),
        ("layers", [], "bounded list"),
    ],
)
def test_qwen_rejects_bad_schema(field, value, message):
    graph, _ = _graph()
    graph[field] = value
    with pytest.raises(NativeModelConfigError, match=message):
        parse_qwen2_config(json.dumps(graph).encode())


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (b'{"architecture":"first","architecture":"second"}', "duplicate"),
        (b'{"architecture":"\xff"}', "invalid native model config JSON"),
        (b"[]", "must be a JSON object"),
        (b" " * (256 * 1024 + 1), "encoded byte limit"),
    ],
)
def test_qwen_rejects_invalid_json(raw, message):
    with pytest.raises(NativeModelConfigError, match=message):
        parse_qwen2_config(raw)


def test_qwen_checks_exact_projection_fields_and_shape_roles():
    graph, shapes = _graph()
    del graph["layers"][0]["q_proj"]["bias_slot"]
    with pytest.raises(NativeModelConfigError, match="q_proj must specify"):
        qwen2_config.validate_qwen2_config(graph)

    graph, shapes = _graph()
    config = qwen2_config.validate_qwen2_config(graph)
    bad_slot = graph["layers"][1]["k_proj"]["weight_slot"]
    wrong_shapes = list(shapes)
    wrong_shapes[bad_slot] = (8, 8)
    with pytest.raises(NativeModelConfigError, match=r"layers\[1\]\.k_proj\.weight_slot must have shape"):
        validate_qwen2_arena(config, _index(wrong_shapes))
    with pytest.raises(NativeModelConfigError, match="embedding_slot must use a plain"):
        validate_qwen2_arena(config, _index(shapes, bases=(config["embedding_slot"],)))
    config["layers"][0]["q_proj"]["weight_slot"] = len(shapes)
    with pytest.raises(NativeModelConfigError, match="missing tensor slot"):
        validate_qwen2_arena(config, _index(shapes))


def _verified_config_gate(tmp_path, document):
    member = tmp_path / "native_config.json"
    member.write_text(json.dumps(document), encoding="utf-8")
    return BundleGate(tmp_path, BundleManifest.from_root(tmp_path, [member.name]))


def test_native_dispatch_passes_verified_bundle_and_explicit_device(tmp_path, monkeypatch):
    graph, _ = _graph()
    gate = _verified_config_gate(tmp_path, graph)
    verified = gate.verify()
    sentinel = object()

    def load(bundle, document, *, key, device):
        assert bundle is verified
        assert document == graph
        assert key == b"test fixture"
        assert device == "cuda:1"
        return sentinel

    monkeypatch.setattr(qwen2_config, "load_qwen2", load)
    out = gate.initialize(
        lambda bundle: NativeCausalLM.from_pretrained(bundle, key=b"test fixture", device="cuda:1")
    )
    assert out is gate.payload is sentinel
    assert gate.state is BundleState.READY


def test_qwen_incompatible_arena_does_not_publish_ready(tmp_path, monkeypatch):
    graph, shapes = _graph()
    gate = _verified_config_gate(tmp_path, graph)

    def bind(bundle, arena_manifest, *, key, device):
        assert bundle.root == tmp_path
        assert arena_manifest == graph["arena_manifest"]
        assert key is None
        assert device == "cpu"
        return SimpleNamespace(manifest=_index(shapes[:3]))

    monkeypatch.setattr(qwen2_config.NativeRuntime, "from_bundle", staticmethod(bind))
    with pytest.raises(NativeModelConfigError, match="missing tensor slot"):
        gate.initialize(NativeCausalLM.from_pretrained)
    assert gate.state is BundleState.FAILED


@pytest.mark.parametrize(
    ("key", "message"),
    [(None, "explicit operator key"), (b"short", "32 to 4096 bytes"), (bytes(32), "does not match")],
)
def test_qwen_mismatched_vocab_config_cannot_bind_arena(tmp_path, monkeypatch, key, message):
    from shieldtorch import _core

    graph, _ = _graph()
    graph["vocab_layout"] = _layout()
    gate = _verified_config_gate(tmp_path, graph)

    def forbidden(*args, **kwargs):
        pytest.fail("layout configuration must match before deriving rows or binding the arena")

    monkeypatch.setattr(qwen2_config.NativeRuntime, "from_bundle", staticmethod(forbidden))
    monkeypatch.setattr(_core, "_qwen2_vocab_permutation", forbidden, raising=False)
    # Keep these sequencing tests independent of the C++ layout helper
    # known-answer and real-arena tests.
    monkeypatch.setattr(_core, "_qwen2_vocab_key_tag", lambda *args: "0" * 64, raising=False)
    with pytest.raises(NativeModelConfigError, match=message):
        gate.initialize(lambda bundle: NativeCausalLM.from_pretrained(bundle, key=key))
    assert gate.state is BundleState.FAILED


def test_legacy_rejects_explicit_cuda_instead_of_falling_back(tmp_path):
    gate = _verified_config_gate(tmp_path, {
        "schema_version": 1, "architecture": "shieldtorch-linear-causal-v1",
        "arena_manifest": "arena.json", "embedding_slot": 0,
        "layers": [{"op": "linear", "weight_slot": 1, "bias_slot": None}],
    })
    with pytest.raises(NativeModelConfigError, match="supports device='cpu' only"):
        gate.initialize(lambda bundle: NativeCausalLM.from_pretrained(bundle, device="cuda"))
    assert gate.state is BundleState.FAILED
