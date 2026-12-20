"""Functional tests for the adapters used by converted model scripts."""

from __future__ import annotations

from pathlib import Path

import pytest

from shieldtorch.bundle import BundleGate, BundleState, VerifiedBundle
from shieldtorch.manifest import BundleManifest
from shieldtorch.neurosymbolic import RoleBoundaryError, ValidatedContext
from shieldtorch.runtime import requires_validated_roles, requires_verified_bundle


@pytest.fixture
def bundle_gate(tmp_path: Path) -> BundleGate:
    (tmp_path / "config.json").write_bytes(b"{}")
    manifest = BundleManifest.from_root(tmp_path, ["config.json"])
    return BundleGate(tmp_path, manifest, required_paths=["config.json"])


def test_model_adapter_receives_verified_bundle_and_preserves_args(bundle_gate: BundleGate) -> None:
    @requires_verified_bundle
    def build(bundle: VerifiedBundle, name: str, *, multiplier: int) -> bytes:
        assert bundle_gate.state is BundleState.VERIFIED
        assert isinstance(bundle, VerifiedBundle)
        return bundle.path(name).read_bytes() * multiplier

    assert build("config.json", bundle_gate=bundle_gate, multiplier=2) == b"{}{}"
    assert bundle_gate.ready
    assert bundle_gate.payload == b"{}{}"


def test_missing_member_prevents_original_model_callback(tmp_path: Path, bundle_gate: BundleGate) -> None:
    (tmp_path / "config.json").unlink()
    calls = []

    @requires_verified_bundle
    def build(bundle: VerifiedBundle) -> None:
        calls.append(bundle)

    with pytest.raises(FileNotFoundError):
        build(bundle_gate=bundle_gate)
    assert not calls
    assert bundle_gate.state is BundleState.FAILED
    assert not bundle_gate.ready


def test_model_adapter_requires_explicit_gate() -> None:
    @requires_verified_bundle
    def build(bundle: VerifiedBundle) -> None:
        pytest.fail("the model callback ran without a deployment gate")

    with pytest.raises(TypeError, match="bundle_gate"):
        build()
    with pytest.raises(TypeError, match="BundleGate"):
        build(bundle_gate=object())


def test_model_callback_failure_does_not_publish(bundle_gate: BundleGate) -> None:
    @requires_verified_bundle
    def build(bundle: VerifiedBundle) -> None:
        raise ValueError("model configuration is invalid")

    with pytest.raises(ValueError, match="model configuration"):
        build(bundle_gate=bundle_gate)
    assert bundle_gate.state is BundleState.FAILED
    assert not bundle_gate.ready


def test_prompt_adapter_passes_typed_roles_without_altering_text() -> None:
    @requires_validated_roles
    def handle(context: ValidatedContext, prefix: str, *, suffix: str) -> tuple[str, str, str]:
        assert isinstance(context, ValidatedContext)
        return prefix + suffix, context.system_text, context.user_text

    assert handle(
        "result", system_text="Отвечай кратко.", user_text="Первый вопрос?\nВторой?", suffix=":",
    ) == ("result:", "Отвечай кратко.", "Первый вопрос?\nВторой?")


def test_invalid_role_content_prevents_original_prompt_callback() -> None:
    @requires_validated_roles
    def handle(context: ValidatedContext) -> None:
        pytest.fail("the prompt callback ran with invalid role inputs")

    with pytest.raises(RoleBoundaryError):
        handle(system_text="Trusted system input", user_text="invalid\x00text")


@pytest.mark.parametrize("adapter", [requires_verified_bundle, requires_validated_roles])
def test_decorators_reject_async_and_generator_functions(adapter) -> None:
    async def asynchronous(first):
        pytest.fail("the async callback should not run")

    def generator(first):
        yield first

    for callback in (asynchronous, generator):
        with pytest.raises(TypeError, match="synchronous"):
            adapter(callback)


def test_unexpected_lazy_result_is_not_published(bundle_gate: BundleGate) -> None:
    async def lazy_load():
        return "not an initialized model"

    @requires_verified_bundle
    def build(bundle: VerifiedBundle):
        return lazy_load()

    with pytest.raises(TypeError, match="completed result"):
        build(bundle_gate=bundle_gate)
    assert bundle_gate.state is BundleState.FAILED
    assert not bundle_gate.ready
