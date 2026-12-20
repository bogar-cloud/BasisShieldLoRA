"""Ordinary linked checkpoint and atomic release publication regression tests."""

from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event

import pytest
import torch
from torch import nn

pytest.importorskip("numpy")
ed25519 = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519")

from experiments.v2_hash_chain import shield_v2
from experiments.v2_hash_chain.inference_state import (
    InferenceContext,
    SnapshotStore,
    SnapshotUnavailableError,
)
from experiments.v2_hash_chain.release_artifact import (
    ArtifactIntegrityError,
    ArtifactLoad,
    ArtifactState,
    ArtifactStateError,
    ReadyRelease,
    ReleaseManifest,
)
from experiments.v2_hash_chain.shield_v2 import BasisShieldLoRAV2, BasisShieldV2Key

WIDTH = 3
RANK = 2
LAYER_IDS = tuple(f"model.layers.{i}.proj" for i in range(3))
CHECKPOINT_NAMES = frozenset(
    f"{i}.{name}"
    for i in range(len(LAYER_IDS))
    for name in ("A_prime", "B_prime", "base_linear.weight", "base_linear.bias")
)


@pytest.fixture(autouse=True)
def python_reference_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    # This suite checks the ordinary Python/CPU path, not extension installation.
    monkeypatch.setattr(shield_v2, "load_native_extension", lambda: None)


def _linked_stack(seed: int) -> tuple[nn.ModuleList, list[BasisShieldV2Key]]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    modules = nn.ModuleList()
    keys: list[BasisShieldV2Key] = []
    for layer_id in LAYER_IDS:
        key = BasisShieldV2Key.from_secret(
            b"ordinary test-only fixture", layer_id, WIDTH, WIDTH, RANK, pool_size=5
        )
        base = nn.Linear(WIDTH, WIDTH, dtype=torch.float32)
        with torch.no_grad():
            base.weight.copy_(torch.randn((WIDTH, WIDTH), generator=generator) / 4)
            base.bias.copy_(torch.randn(WIDTH, generator=generator) / 4)
        adapter_a = torch.randn((WIDTH, RANK), generator=generator) / 8
        adapter_b = torch.randn((RANK, WIDTH), generator=generator) / 8
        layer = BasisShieldLoRAV2.from_plain_lora(
            base, adapter_a, adapter_b, key, lora_alpha=2.0
        )
        layer.bind_weights(key, prev_layer=modules[-1] if modules else None)
        modules.append(layer.eval())
        keys.append(key)
    return modules, keys


def _run_stack(
    modules: nn.ModuleList, x: torch.Tensor, context: InferenceContext
) -> torch.Tensor:
    with torch.no_grad():
        for layer in modules:
            x = layer(x, context=context)
        return x


def test_linked_layers_checkpoint_has_unique_parameters_and_round_trips() -> None:
    original, _ = _linked_stack(11)
    state = original.state_dict()
    assert state.keys() == CHECKPOINT_NAMES
    assert dict(original.named_parameters()).keys() == CHECKPOINT_NAMES
    assert len({tensor.data_ptr() for tensor in state.values()}) == len(CHECKPOINT_NAMES)
    assert original[0].previous_link is None
    for i in range(1, len(LAYER_IDS)):
        link = original[i].previous_link
        assert link is not None
        assert link.layer_id == LAYER_IDS[i - 1]
        assert link.adapter_hash == shield_v2.compute_adapter_hash(
            original[i - 1].A_prime, original[i - 1].B_prime
        )

    buffer = io.BytesIO()
    torch.save(state, buffer)
    checkpoint = buffer.getvalue()
    signer = ed25519.Ed25519PrivateKey.generate()
    manifest = ReleaseManifest.from_artifact(checkpoint, LAYER_IDS).to_bytes()
    candidate = ArtifactLoad[nn.ModuleList](checkpoint, manifest, signer.sign(manifest))
    candidate.verify(signer.public_key().public_bytes_raw(), LAYER_IDS)

    def restore(verified: bytes, metadata: ReleaseManifest) -> nn.ModuleList:
        assert metadata.layer_ids == LAYER_IDS
        restored_state = torch.load(io.BytesIO(verified), map_location="cpu", weights_only=True)
        modules, keys = _linked_stack(97)
        modules.load_state_dict(restored_state, strict=True)
        for i, (layer, key) in enumerate(zip(modules, keys, strict=True)):
            layer.bind_weights(key, prev_layer=modules[i - 1] if i else None)
            assert layer.previous_link == original[i].previous_link
        return modules

    candidate.bind(restore)
    store = SnapshotStore[nn.ModuleList]()
    store.publish(candidate.mark_ready())
    restored = store.capture().payload
    assert restored.state_dict().keys() == CHECKPOINT_NAMES
    x = torch.tensor([[0.5, 1.0, -0.5], [0.2, -0.3, 0.4]], dtype=torch.float32)
    for seed in (0, 257, (1 << 64) - 1):
        context = InferenceContext(token_seed=seed)
        expected = _run_stack(original, x, context)
        assert torch.isfinite(expected).all()
        assert torch.equal(_run_stack(restored, x, context), expected)


def test_rebinding_as_first_layer_clears_previous_link() -> None:
    stack, keys = _linked_stack(12)
    assert stack[1].previous_link is not None
    stack[1].bind_weights(keys[1])
    assert stack[1].previous_link is None
    assert stack.state_dict().keys() == CHECKPOINT_NAMES


def test_explicit_context_matches_sequential_forward_across_threads() -> None:
    stack, _ = _linked_stack(13)
    contexts = tuple(InferenceContext(token_seed=257 * i) for i in range(16))
    x = torch.tensor([[0.5, 1.0, -0.5]], dtype=torch.float32)
    expected = [_run_stack(stack, x, ctx) for ctx in contexts]

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(_run_stack, stack, x, ctx) for ctx in contexts]
        observed = [f.result(timeout=10) for f in futures]

    assert all(
        torch.isfinite(actual).all() and torch.equal(actual, reference)
        for actual, reference in zip(observed, expected, strict=True)
    )


@dataclass(frozen=True)
class _ServingPayload:
    data: bytes


def _load(artifact: bytes, signer) -> ArtifactLoad[_ServingPayload]:
    manifest = ReleaseManifest.from_artifact(artifact, LAYER_IDS).to_bytes()
    return ArtifactLoad(artifact, manifest, signer.sign(manifest))


def _make_ready(artifact: bytes, signer) -> ReadyRelease[_ServingPayload]:
    release = _load(artifact, signer)
    release.verify(signer.public_key().public_bytes_raw(), LAYER_IDS)
    release.bind(lambda data, _manifest: _ServingPayload(data))
    return release.mark_ready()


def test_only_ready_snapshot_replaces_current_release_and_readers_keep_old_one() -> None:
    signer = ed25519.Ed25519PrivateKey.generate()
    store = SnapshotStore[_ServingPayload]()
    with pytest.raises(SnapshotUnavailableError):
        store.capture()
    first = _make_ready(b"release 1", signer)
    store.publish(first)

    old_request_started = Event()
    allow_old_request_finish = Event()
    candidate_binding_started = Event()
    allow_candidate_to_bind = Event()

    def use_old_snapshot() -> ReadyRelease[_ServingPayload]:
        captured = store.capture()
        old_request_started.set()
        assert allow_old_request_finish.wait(10)
        return captured

    def build_replacement() -> ReadyRelease[_ServingPayload]:
        candidate = _load(b"release 2", signer)
        candidate.verify(signer.public_key().public_bytes_raw(), LAYER_IDS)

        def bind(data: bytes, _manifest: ReleaseManifest) -> _ServingPayload:
            candidate_binding_started.set()
            assert allow_candidate_to_bind.wait(10)
            return _ServingPayload(data)

        candidate.bind(bind)
        return candidate.mark_ready()

    with ThreadPoolExecutor(max_workers=2) as executor:
        try:
            pending_old_request = executor.submit(use_old_snapshot)
            assert old_request_started.wait(10)
            pending_replacement = executor.submit(store.reload, build_replacement)
            assert candidate_binding_started.wait(10)
            assert store.capture() is first
            allow_candidate_to_bind.set()

            second = pending_replacement.result(timeout=10)
            assert store.capture() is second
            assert second.payload == _ServingPayload(b"release 2")
            allow_old_request_finish.set()
            assert pending_old_request.result(timeout=10) is first
            assert first.payload == _ServingPayload(b"release 1")
        finally:
            allow_candidate_to_bind.set()
            allow_old_request_finish.set()


def test_failed_release_never_replaces_active_snapshot() -> None:
    signer = ed25519.Ed25519PrivateKey.generate()
    store = SnapshotStore[_ServingPayload]()
    first = _make_ready(b"active release", signer)
    store.publish(first)

    new_artifact = b"candidate release"
    manifest = ReleaseManifest.from_artifact(new_artifact, LAYER_IDS).to_bytes()
    # Generic malformed/truncated artifact: must not reach ready or publication.
    failed = ArtifactLoad[_ServingPayload](
        new_artifact[:-1], manifest, signer.sign(manifest)
    )

    def build_failed_release() -> ReadyRelease[_ServingPayload]:
        failed.verify(signer.public_key().public_bytes_raw(), LAYER_IDS)
        pytest.fail("incomplete artifact reached the binder")

    with pytest.raises(ArtifactIntegrityError):
        store.reload(build_failed_release)
    assert failed.state is ArtifactState.FAILED
    with pytest.raises(ArtifactStateError):
        failed.mark_ready()
    assert store.capture() is first
