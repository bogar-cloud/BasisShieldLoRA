"""Synthetic v2 tensor-contract and legacy serialization fixtures."""

import sys

import pytest
import torch
from torch import nn

from experiments.v2_hash_chain import shield_v2
from experiments.v2_hash_chain.shield_v2 import (
    BasisShieldLoRAV2,
    BasisShieldV2Key,
    compute_adapter_hash,
    compute_weight_digest,
)


# Version 1 hashes the native int64 or float32 representation. These values
# were generated independently from the known bytes, not from either helper.
WEIGHT_GOLDEN = {
    "little": "d5c13ab8f36af229a7579921e7165230d2e658371f4ad06e9eaa51f82099e030",
    "big": "128412adca8662adec65bec68da450e6f024e1eb023a97e1627be5fa969d6e2d",
}
ADAPTER_GOLDEN = {
    "little": "454e7996ca523603bdc02ae7ef0b274f58ddccf05445e5179b8cd39423efd943",
    "big": "d3189bb59493699cdcf103d93132bab18dc25d062c92e0b8835217c4ce032068",
}
SIGNED_INT64_MIN_GOLDEN = {
    "little": "e6ad6c9a3a3b7658c35bacf6553fcb8ffe34387534a648fe18f875b8f7a86ddb",
    "big": "b1b0bee5378188f5250138bcce25855f2617f9c55b20b9628e13d367c47404a9",
}


def _key(**kwargs):
    return BasisShieldV2Key.from_secret(
        b"synthetic-fixture",
        "model.layers.0.projection",
        **({"in_features": 3, "out_features": 2, "rank": 2, "pool_size": 2} | kwargs),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_weight_digest_native_int64_golden(dtype):
    # Exact quantized result [21, 6, -6], including a signed component.
    weights = torch.tensor([[1.5, -2, 0.5], [0.5, 0.25, 1.5], [-1, 0, 1]], dtype=dtype)
    probe = torch.tensor([2, -1, 0.5], dtype=dtype)
    assert compute_weight_digest(weights, probe, eps=0.25).hex() == WEIGHT_GOLDEN[sys.byteorder]


def test_weight_digest_accepts_signed_int64_lower_bound():
    digest = compute_weight_digest(-torch.ones(1, 1), torch.ones(1), eps=2.0**-63)
    assert digest.hex() == SIGNED_INT64_MIN_GOLDEN[sys.byteorder]


@pytest.mark.parametrize("noncontiguous", [False, True])
def test_adapter_hash_native_float32_golden(noncontiguous):
    a = torch.tensor([[1.5, -2], [0.25, 0], [4, -0.5]], dtype=torch.bfloat16)
    b = torch.tensor([[2, -1], [0.25, 3]], dtype=torch.float64)
    if noncontiguous:
        a = a.T.contiguous().T
        assert not a.is_contiguous()
    assert compute_adapter_hash(a, b).hex() == ADAPTER_GOLDEN[sys.byteorder]


def test_hmac_backend_rfc_4231_case_one():
    # Standard known-answer fixture, not a production key or checkpoint.
    expected = "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
    assert shield_v2._hmac_bytes(b"\x0b" * 20, b"Hi There").hex() == expected


@pytest.mark.parametrize("eps", [0, -0.5, float("nan"), float("inf"), -float("inf")])
def test_weight_digest_rejects_nonpositive_or_nonfinite_eps(eps):
    with pytest.raises(ValueError):
        compute_weight_digest(torch.ones(2, 3), torch.ones(3), eps=eps)


@pytest.mark.parametrize("eps", [True, "0.01", None])
def test_weight_digest_rejects_eps_wrong_type(eps):
    with pytest.raises(TypeError):
        compute_weight_digest(torch.ones(2, 3), torch.ones(3), eps=eps)


@pytest.mark.parametrize(
    "weight_shape,probe_shape",
    [((3,), (3,)), ((2, 3), (3, 1)), ((2, 3), (2,)), ((0, 3), (3,))],
)
def test_weight_digest_rejects_malformed_shapes(weight_shape, probe_shape):
    with pytest.raises(ValueError):
        compute_weight_digest(torch.ones(weight_shape), torch.ones(probe_shape))


@pytest.mark.parametrize("a_shape,b_shape", [((2,), (2, 3)), ((3, 2), (3, 3)), ((3, 0), (0, 2))])
def test_adapter_hash_rejects_malformed_shapes(a_shape, b_shape):
    with pytest.raises(ValueError):
        compute_adapter_hash(torch.ones(a_shape), torch.ones(b_shape))


@pytest.mark.parametrize("dtype", [torch.int32, torch.bool, torch.complex64])
def test_digest_helpers_reject_unsupported_dtype(dtype):
    with pytest.raises(TypeError):
        compute_weight_digest(torch.ones(2, 3, dtype=dtype), torch.ones(3))
    with pytest.raises(TypeError):
        compute_weight_digest(torch.ones(2, 3), torch.ones(3, dtype=dtype))
    with pytest.raises(TypeError):
        compute_adapter_hash(torch.ones(3, 2), torch.ones(2, 2, dtype=dtype))


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf"), -float("inf")])
def test_digest_helpers_reject_nonfinite_tensors(nonfinite):
    weight, probe = torch.ones(2, 3), torch.ones(3)
    a, b = torch.ones(3, 2), torch.ones(2, 2)
    weight[0, 0] = probe[0] = a[0, 0] = b[0, 0] = nonfinite
    with pytest.raises(ValueError):
        compute_weight_digest(weight, torch.ones_like(probe))
    with pytest.raises(ValueError):
        compute_weight_digest(torch.ones_like(weight), probe)
    with pytest.raises(ValueError):
        compute_adapter_hash(a, torch.ones_like(b))
    with pytest.raises(ValueError):
        compute_adapter_hash(torch.ones_like(a), b)


def test_digest_helpers_reject_overflow_in_intermediate_numeric_format():
    with pytest.raises(ValueError):
        compute_weight_digest(torch.ones(1, 1), torch.ones(1), eps=2.0**-63)
    with pytest.raises(ValueError):
        compute_adapter_hash(torch.full((1, 1), 1e100, dtype=torch.float64), torch.ones(1, 1))


@pytest.mark.parametrize("field", ["pool_size", "rank", "in_features", "out_features"])
@pytest.mark.parametrize(
    "value,error", [(0, ValueError), (-1, ValueError), (True, TypeError), (2.5, TypeError)]
)
def test_key_requires_positive_integer_dimensions(field, value, error):
    with pytest.raises(error):
        _key(**{field: value})


def test_key_accepts_single_slot_pool():
    key = _key(pool_size=1)
    assert key.q_pool.shape == (1, 2, 2)
    assert key.out_sign_pool.shape == (1, 2)


def test_key_requires_supported_floating_dtype():
    with pytest.raises(TypeError, match="dtype"):
        _key(dtype=torch.int64)


@pytest.mark.parametrize("part", ["pool_shape", "probe_dtype"])
def test_layer_load_rejects_mismatched_key_tensor_metadata(part):
    key = _key()
    if part == "pool_shape":
        key.q_pool = key.q_pool[:1]
        error, field = ValueError, "q_pool"
    else:
        key.probe_v = key.probe_v.to(torch.float64)
        error, field = TypeError, "probe_v"
    with pytest.raises(error, match=field):
        BasisShieldLoRAV2(nn.Linear(3, 2), rank=2, key=key)


def test_layer_load_rejects_nonfinite_base_bias_and_eps():
    invalid_base = nn.Linear(3, 2, bias=True)
    with torch.no_grad():
        invalid_base.bias[0] = float("nan")
    with pytest.raises(ValueError, match="bias"):
        BasisShieldLoRAV2(invalid_base, rank=2)
    with pytest.raises(ValueError, match="eps_digest"):
        BasisShieldLoRAV2(nn.Linear(3, 2), rank=2, eps_digest=float("inf"))


@pytest.mark.parametrize("part", ["a_shape", "b_shape", "a_dtype", "b_nonfinite"])
def test_plain_adapter_binding_rejects_invalid_tensors(part):
    base = nn.Linear(3, 2, bias=False)
    a, b = torch.ones(3, 2), torch.ones(2, 2)
    if part == "a_shape":
        a = a[0]
    elif part == "b_shape":
        b = b[:, :1]
    elif part == "a_dtype":
        a = a.to(torch.int32)
    else:
        b[0, 0] = float("nan")
    error = TypeError if part == "a_dtype" else ValueError
    with pytest.raises(error):
        BasisShieldLoRAV2.from_plain_lora(base, a, b, _key())


def test_plain_adapter_binding_rejects_nonfinite_cast_result():
    a = torch.full((3, 2), 1e5, dtype=torch.float32)
    b = torch.ones(2, 2)
    with pytest.raises(ValueError, match="A after"):
        BasisShieldLoRAV2.from_plain_lora(nn.Linear(3, 2), a, b, _key(), lora_dtype=torch.float16)


def test_ordinary_checkpoint_tensors_bind_and_match_plain_forward(tmp_path, monkeypatch):
    monkeypatch.setattr(shield_v2, "load_native_extension", lambda: None)
    checkpoint_path = tmp_path / "synthetic-adapter.pt"
    torch.save(
        {"a": torch.eye(3, 2), "b": torch.tensor([[2.0, -1.0], [0.0, 0.5]])},
        checkpoint_path,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    base = nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        base.weight.copy_(torch.tensor([[2.0, 0.0, 1.0], [0.0, 1.0, 0.0]]))
    model = BasisShieldLoRAV2.from_plain_lora(
        base, checkpoint["a"], checkpoint["b"], _key(), lora_alpha=2
    )
    x = torch.tensor([[1.0, 2.0, 3.0], [-1.0, -2.0, 0.0]])
    expected = base(x) + x @ checkpoint["a"] @ checkpoint["b"]
    torch.testing.assert_close(model(x, token_seed=1), expected, atol=1e-6, rtol=1e-6)
