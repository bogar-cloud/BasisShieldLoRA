"""Functional readiness checks for an operator-supplied Qwen2 layout key."""

import hashlib
import os

import pytest

from test_shieldtorch_qwen_roundtrip import _PROMPT, _reference, _snapshot, np

from shieldtorch.bundle import BundleGate, BundleState, BundleStateError
from shieldtorch.manifest import BundleManifest
from shieldtorch.native_model import NativeCausalLM, NativeModelConfigError
from shieldtorch.native_runtime import NativeRuntime
from shieldtorch.pack_qwen2 import pack_qwen2

pytestmark = pytest.mark.skipif(os.name == "nt", reason="packing fixture uses a POSIX private key file")
_PACKING_KEY = bytes(range(32))


@pytest.fixture
def keyed_bundle(tmp_path):
    source = tmp_path / "source"
    cfg, weights = _snapshot(source, tied=True)
    source_manifest = BundleManifest.from_root(source, ("config.json", "model.safetensors"))
    source_digest = hashlib.sha256(source_manifest.to_bytes()).hexdigest()
    key_path = tmp_path / "layout.key"
    key_path.touch(mode=0o600)
    key_path.write_bytes(_PACKING_KEY)
    root = tmp_path / "keyed"
    manifest_path = pack_qwen2(
        source, root, dtype="float16", vocab_key_file=key_path, vocab_source_digest_hex=source_digest,
    )
    manifest = BundleManifest.from_bytes(manifest_path.read_bytes())
    rounded = {name: data.astype(np.float16).astype(np.float64) for name, data in weights.items()}
    return root, manifest, cfg, rounded


@pytest.mark.parametrize(
    ("key", "message"),
    [
        (None, "vocab_layout requires an explicit operator key"),
        (bytes(range(32, 64)), "vocab_layout key does not match the verified metadata"),
    ],
    ids=("missing-key", "misconfigured-key"),
)
def test_verified_keyed_bundle_stays_unready_without_configured_key(keyed_bundle, monkeypatch, key, message):
    root, manifest, _, _ = keyed_bundle
    gate = BundleGate(root, manifest)
    gate.verify()
    assert gate.state is BundleState.VERIFIED and not gate.ready

    def unexpected_arena_binding(*args, **kwargs):
        pytest.fail("the vocabulary key must be validated before binding the arena")

    monkeypatch.setattr(NativeRuntime, "from_bundle", unexpected_arena_binding)
    with pytest.raises(NativeModelConfigError, match=message):
        gate.initialize(lambda verified: NativeCausalLM.from_pretrained(verified, key=key))
    assert gate.state is BundleState.FAILED and not gate.ready
    with pytest.raises(BundleStateError, match="bundle is not ready"):
        _ = gate.payload


def test_verified_keyed_bundle_publishes_model_with_logical_token_ids(keyed_bundle):
    root, manifest, cfg, weights = keyed_bundle
    gate = BundleGate(root, manifest)
    gate.verify()
    model = gate.initialize(lambda verified: NativeCausalLM.from_pretrained(verified, key=_PACKING_KEY))
    assert gate.state is BundleState.READY and gate.ready and gate.payload is model

    expected = _reference(cfg, weights, _PROMPT)
    np.testing.assert_allclose(model.forward(_PROMPT).logits, expected, rtol=3e-5, atol=6e-6)
    next_id = np.asarray([[np.argmax(expected[0, -1])]], dtype=np.int64)
    expected_ids = np.concatenate((_PROMPT, next_id), axis=1)
    np.testing.assert_array_equal(model.generate(_PROMPT, max_new_tokens=1), expected_ids)
