"""Contract tests for the ordinary v2 chain-index input format."""
from __future__ import annotations

import hmac

import pytest

from experiments.v2_hash_chain.shield_v2 import BasisShieldV2Key


WEIGHT_DIGEST = bytes(range(32))
PREV_ADAPTER_HASH = bytes(range(32, 64))
SECRET = "тестовый ключ"


@pytest.fixture(scope="module")
def key() -> BasisShieldV2Key:
    return BasisShieldV2Key.from_secret(SECRET, "layer.0", 2, 2, 1, pool_size=7)


@pytest.mark.parametrize("token_seed", [0, 257, (1 << 64) - 1])
def test_valid_chain_index_preserves_byte_format(
    key: BasisShieldV2Key, token_seed: int
) -> None:
    data = WEIGHT_DIGEST + PREV_ADAPTER_HASH + token_seed.to_bytes(8, "big")
    digest = hmac.digest(SECRET.encode("utf-8"), data, "sha256")
    expected = int.from_bytes(digest[:4], "big") % 7
    assert key.derive_chain_index(WEIGHT_DIGEST, PREV_ADAPTER_HASH, token_seed) == expected


@pytest.mark.parametrize("field", ["weight_digest", "prev_adapter_hash"])
@pytest.mark.parametrize(
    ("value", "error"),
    [(b"", ValueError), (bytes(31), ValueError), (bytes(33), ValueError), ("", TypeError)],
)
def test_malformed_digest_is_rejected(
    key: BasisShieldV2Key, field: str, value: object, error: type[Exception]
) -> None:
    fields = {"weight_digest": WEIGHT_DIGEST, "prev_adapter_hash": PREV_ADAPTER_HASH}
    fields[field] = value
    with pytest.raises(error, match=field):
        key.derive_chain_index(**fields, token_seed=0)


@pytest.mark.parametrize(
    ("value", "error"),
    [(-1, ValueError), (1 << 64, ValueError), (True, TypeError), (0.0, TypeError)],
)
def test_invalid_token_seed_is_rejected(
    key: BasisShieldV2Key, value: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="token_seed"):
        key.derive_chain_index(WEIGHT_DIGEST, PREV_ADAPTER_HASH, value)


@pytest.mark.parametrize(
    ("secret", "error"),
    [(b"", ValueError), ("", ValueError), (None, TypeError)],
)
def test_invalid_secret_is_rejected(secret: object, error: type[Exception]) -> None:
    with pytest.raises(error, match="secret"):
        BasisShieldV2Key.from_secret(secret, "layer.0", 2, 2, 1, pool_size=1)
