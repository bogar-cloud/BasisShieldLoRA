"""Documented normal CPU CLI and generic rejection tests on synthetic fixtures."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys

import pytest
import torch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from experiments.v2_hash_chain import inference_cli, shield_v2
from experiments.v2_hash_chain.release_artifact import ReleaseManifest


def _fixture_files(tmp_path, *, state=None, layer_order=("layer.0",)):
    signer = Ed25519PrivateKey.generate()
    secret = os.urandom(32)
    if state is None:
        base = torch.nn.Linear(2, 1, dtype=torch.float32)
        with torch.no_grad():
            base.weight.copy_(torch.tensor([[2.0, 3.0]]))
            base.bias.copy_(torch.tensor([1.0]))
        key = shield_v2.BasisShieldV2Key.from_secret(secret, "layer.0", 2, 1, 1, pool_size=3)
        layer = shield_v2.BasisShieldLoRAV2.from_plain_lora(
            base, torch.tensor([[0.5], [1.0]]), torch.tensor([[2.0]]), key, lora_alpha=1.0,
        )
        state = {f"layer.0.{name}": tensor for name, tensor in layer.state_dict().items()}
    stream = io.BytesIO()
    torch.save(state, stream)
    artifact = stream.getvalue()
    manifest = ReleaseManifest.from_artifact(artifact, layer_order).to_bytes()
    config = {
        "version": 1,
        "layers": [
            {"id": "layer.0", "in_features": 2, "out_features": 1, "rank": 1,
             "alpha": 1.0, "pool_size": 3, "bias": True},
        ],
    }
    paths = {
        "artifact": artifact, "manifest": manifest, "signature": signer.sign(manifest),
        "public-key": signer.public_key().public_bytes_raw(), "secret-file": secret,
        "config": json.dumps(config).encode(), "input": b"[[1.0,2.0],[0.0,1.0]]",
    }
    flags = ["run", "--seed", "42"]
    for label, content in paths.items():
        path = tmp_path / label
        path.write_bytes(content)
        if label == "secret-file":
            path.chmod(0o600)
        flags.extend([f"--{label}", str(path)])
    return flags


def test_module_smoke_uses_reference_backend() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "experiments.v2_hash_chain.inference_cli", "smoke"],
        capture_output=True, text=True, timeout=30, check=True,
    )
    assert json.loads(proc.stdout) == {
        "backend": "torch-cpu-reference", "state": "ready", "schema_version": 1, "output": [[2.0]],
    }


@pytest.mark.skipif(os.name != "posix", reason="private runtime file contract is POSIX")
def test_signed_file_run_uses_snapshot_and_no_native_compile(tmp_path, capsys, monkeypatch) -> None:
    argv = _fixture_files(tmp_path)

    def unexpected_native_call(*args, **kwargs):
        pytest.fail("CPU reference CLI must not invoke the native loader")

    monkeypatch.setattr(shield_v2, "load_native_extension", unexpected_native_call)
    assert inference_cli.main(argv) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == {"backend": "torch-cpu-reference", "state": "ready", "schema_version": 1,
                      "output": [[14.0], [6.0]]}
    assert inference_cli.main([*argv, "--warmups", "1", "--repeats", "3"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["output"] == [[14.0], [6.0]]
    assert result["timing"]["inference"]["repeats"] == 3
    assert set(result["timing"]["startup"]) == {"verify_seconds", "bind_seconds"}


@pytest.mark.skipif(os.name != "posix", reason="private runtime file contract is POSIX")
def test_wrong_release_order_is_refused_before_deserialization(tmp_path, capsys, monkeypatch) -> None:
    argv = _fixture_files(tmp_path, layer_order=("layer.1",))

    def unexpected_deserialization(*args, **kwargs):
        pytest.fail("checkpoint deserialization must occur only after verification")

    monkeypatch.setattr(inference_cli.torch, "load", unexpected_deserialization)
    assert inference_cli.main(argv) == 2
    out = capsys.readouterr()
    assert not out.out
    assert "layer order" in out.err


@pytest.mark.skipif(os.name != "posix", reason="private runtime file contract is POSIX")
def test_invalid_tensor_is_refused_before_publish(tmp_path, capsys, monkeypatch) -> None:
    state = {
        "layer.0.base_linear.weight": torch.tensor([[2.0, 3.0]], dtype=torch.float32),
        "layer.0.base_linear.bias": torch.tensor([1.0], dtype=torch.float32),
        "layer.0.A_prime": torch.zeros((2, 1), dtype=torch.float64),
        "layer.0.B_prime": torch.zeros((1, 1), dtype=torch.float32),
    }
    argv = _fixture_files(tmp_path, state=state)

    def unexpected_publish(*args, **kwargs):
        pytest.fail("an invalid checkpoint must not reach publication")

    monkeypatch.setattr(inference_cli.SnapshotStore, "publish", unexpected_publish)
    assert inference_cli.main(argv) == 2
    out = capsys.readouterr()
    assert not out.out
    assert "finite CPU FP32" in out.err


@pytest.mark.skipif(os.name != "posix", reason="private runtime file contract is POSIX")
def test_runtime_secret_permissions_are_checked(tmp_path, capsys) -> None:
    argv = _fixture_files(tmp_path)
    (tmp_path / "secret-file").chmod(0o640)
    assert inference_cli.main(argv) == 2
    out = capsys.readouterr()
    assert not out.out
    assert "no group/other access" in out.err


@pytest.mark.parametrize("data", [b"[]", b"[[0]]", b"[[1,NaN]]", b"[[true, 0]]", b"[[1e50, 0]]"])
def test_invalid_input_is_refused(data) -> None:
    with pytest.raises(inference_cli.InferenceCLIError):
        inference_cli.parse_input(data, 2)


@pytest.mark.parametrize(
    "data",
    [
        b'{"version":1,"version":1,"layers":[]}',
        b'{"version":true,"layers":[]}',
        b'{"version":1,"layers":[]}',
    ],
)
def test_invalid_config_is_refused(data) -> None:
    with pytest.raises(inference_cli.InferenceCLIError):
        inference_cli.parse_config(data)
