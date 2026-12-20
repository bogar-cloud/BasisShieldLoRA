"""BasisShieldLoRA v2: Weight-bound hash chain, Cayley O(r), and ShieldedRMSNorm."""

from __future__ import annotations

import hashlib
import hmac
import math
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from experiments.v2_hash_chain.build_ext import load_native_extension
from experiments.v2_hash_chain.inference_state import InferenceContext, PreviousLayerLink
from experiments.v2_hash_chain.tensor_validation import (
    finite_real,
    float_dtype,
    float_tensor,
    positive_fp32,
    positive_int,
    require_finite,
    validate_index_tensor,
    validate_linear,
)


_SHA256_DIGEST_SIZE = hashlib.sha256().digest_size
_TOKEN_SEED_BYTES = 8
_MAX_TOKEN_SEED = (1 << (_TOKEN_SEED_BYTES * 8)) - 1


def _hmac_bytes(master_key: bytes, data: bytes) -> bytes:
    return hmac.new(master_key, data, hashlib.sha256).digest()


def _hmac_seed(master_key: bytes, layer_id: str, purpose: str) -> int:
    digest = _hmac_bytes(master_key, f"{layer_id}:{purpose}".encode("utf-8"))
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def cayley_orthogonal(skew: Tensor) -> Tensor:
    """Compute Q = (I - S)(I + S)^{-1} in O(r) for skew-symmetric S = M - M^T."""
    ext = load_native_extension()
    if ext is not None and skew.device.type == "cpu":
        return ext.cayley_orthogonal(skew)
    r = skew.shape[0]
    eye = torch.eye(r, device=skew.device, dtype=skew.dtype)
    # Solve (I + S)^T Q^T = (I - S)^T  => Q = solve((I+S)^T, (I-S)^T)^T
    return torch.linalg.solve((eye + skew).T, (eye - skew).T).T


def _sample_cayley_matrix(
    rank: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mat = torch.randn((rank, rank), generator=gen, dtype=torch.float64) * 0.5
    skew = mat - mat.T
    eye = torch.eye(rank, dtype=torch.float64)
    q = torch.linalg.solve((eye + skew).T, (eye - skew).T).T
    return q.to(device=device, dtype=dtype)


def _sample_signed_permutation(
    dim: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[Tensor, Tensor, Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(dim, generator=gen, dtype=torch.long)
    inv_perm = torch.argsort(perm)
    signs_bits = torch.randint(0, 2, (dim,), generator=gen, dtype=torch.int64)
    signs = (signs_bits * 2 - 1).to(dtype=dtype)
    return perm.to(device), inv_perm.to(device), signs.to(device)


def compute_weight_digest(
    weight: Tensor,
    probe_v: Tensor,
    eps: float = 1e-3,
) -> bytes:
    """Compute quantized projection digest s_l = round((W_base @ v_l) / eps)."""
    eps = positive_fp32("eps", eps)
    float_tensor("weight", weight, ndim=2, finite=False)
    float_tensor("probe_v", probe_v, shape=(weight.shape[1],), finite=False)
    with torch.no_grad():
        weight_fp32 = weight.detach().float()
        probe_fp32 = probe_v.detach().to(
            device=weight.device, dtype=torch.float32
        )
        require_finite("weight after float32 conversion", weight_fp32)
        require_finite("probe_v after float32 conversion", probe_fp32)
        rounded = torch.round((weight_fp32 @ probe_fp32) / eps)
        require_finite("rounded projection", rounded)
        # 2**63 is exact in float32 and bfloat16. Finite float16 values are
        # already in range (possible if the caller is using autocast).
        limit = float(1 << 63)
        if rounded.dtype != torch.float16 and (
            (rounded < -limit) | (rounded >= limit)
        ).any().item():
            raise ValueError("rounded projection must fit in signed int64")
        quantized = rounded.to(torch.int64)
        return hashlib.sha256(quantized.cpu().numpy().tobytes()).digest()


def compute_adapter_hash(A_prime: Tensor, B_prime: Tensor) -> bytes:
    """Compute compact SHA-256 fingerprint of obfuscated adapter tensors."""
    float_tensor("A_prime", A_prime, ndim=2, finite=False)
    float_tensor("B_prime", B_prime, ndim=2, finite=False)
    if A_prime.shape[1] != B_prime.shape[0]:
        raise ValueError("A_prime and B_prime shape must share the same adapter rank")
    with torch.no_grad():
        a = A_prime.detach().float()
        b = B_prime.detach().float()
        require_finite("A_prime after float32 conversion", a)
        require_finite("B_prime after float32 conversion", b)
        h = hashlib.sha256()
        h.update(a.cpu().numpy().tobytes())
        h.update(b.cpu().numpy().tobytes())
        return h.digest()


@dataclass
class BasisShieldV2Key:
    """Key material and precomputed GPU Cayley pool for BasisShieldLoRA v2."""

    master_key: bytes
    layer_id: str
    in_features: int
    out_features: int
    rank: int
    perm1: Tensor
    signs1: Tensor
    perm2: Tensor
    inv_perm2: Tensor
    signs2: Tensor
    Q0: Tensor
    probe_v: Tensor
    q_pool: Tensor  # (pool_size, rank, rank)
    out_sign_pool: Tensor  # (pool_size, out_features) in {-1, +1}
    expected_weight_digest: Optional[bytes] = None
    pool_size: int = 256

    @classmethod
    def from_secret(
        cls,
        secret: Union[str, bytes],
        layer_id: str,
        in_features: int,
        out_features: int,
        rank: int,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
        pool_size: int = 256,
    ) -> "BasisShieldV2Key":
        if type(secret) is str:
            master_key = secret.encode("utf-8")
        elif type(secret) is bytes:
            master_key = secret
        else:
            raise TypeError("secret must be str or bytes")
        if not master_key:
            raise ValueError("secret must not be empty")
        if type(layer_id) is not str:
            raise TypeError("layer_id must be str")
        if not layer_id:
            raise ValueError("layer_id must not be empty")
        # Fail before allocation if the identifier cannot be encoded for v2.
        layer_id.encode("utf-8")
        positive_int("in_features", in_features)
        positive_int("out_features", out_features)
        positive_int("rank", rank)
        positive_int("pool_size", pool_size)
        float_dtype("dtype", dtype)
        dev = torch.device(device)
        if dev.type == "meta":
            raise ValueError("device must be materialized (not meta)")

        perm1, _, signs1 = _sample_signed_permutation(
            in_features, _hmac_seed(master_key, layer_id, "P1"), dev, dtype
        )
        perm2, inv_perm2, signs2 = _sample_signed_permutation(
            out_features, _hmac_seed(master_key, layer_id, "P2"), dev, dtype
        )
        q0 = _sample_cayley_matrix(
            rank, _hmac_seed(master_key, layer_id, "Q0"), dev, dtype
        )

        # Probe vector v_l in R^{d_in}
        gen_v = torch.Generator(device="cpu").manual_seed(
            _hmac_seed(master_key, layer_id, "probe_v")
        )
        probe_v = torch.randn(in_features, generator=gen_v, dtype=torch.float32)
        probe_v = (probe_v / (probe_v.norm() + 1e-8)).to(dev)

        # Precompute Cayley orthogonal pool on GPU/target device
        q_list = [
            _sample_cayley_matrix(
                rank, _hmac_seed(master_key, layer_id, f"QtPool:{i}"), dev, dtype
            )
            for i in range(pool_size)
        ]
        q_pool = torch.stack(q_list, dim=0)

        # Precompute output sign masks for hash-bound auto-break
        gen_s = torch.Generator(device="cpu").manual_seed(
            _hmac_seed(master_key, layer_id, "OutSignPool")
        )
        bits = torch.randint(0, 2, (pool_size, out_features), generator=gen_s)
        out_sign_pool = (bits * 2 - 1).to(device=dev, dtype=dtype)

        return cls(
            master_key=master_key,
            layer_id=layer_id,
            in_features=in_features,
            out_features=out_features,
            rank=rank,
            perm1=perm1,
            signs1=signs1,
            perm2=perm2,
            inv_perm2=inv_perm2,
            signs2=signs2,
            Q0=q0,
            probe_v=probe_v,
            q_pool=q_pool,
            out_sign_pool=out_sign_pool,
            expected_weight_digest=None,
            pool_size=pool_size,
        )

    def derive_chain_index(
        self,
        weight_digest: bytes,
        prev_adapter_hash: bytes,
        token_seed: int,
    ) -> int:
        """Accept two raw SHA-256 digests and an unsigned 64-bit token seed."""
        positive_int("pool_size", self.pool_size)
        for name, value in (
            ("weight_digest", weight_digest),
            ("prev_adapter_hash", prev_adapter_hash),
        ):
            if type(value) is not bytes:
                raise TypeError(f"{name} must be bytes")
            if len(value) != _SHA256_DIGEST_SIZE:
                raise ValueError(f"{name} must be {_SHA256_DIGEST_SIZE} bytes")
        if type(token_seed) is not int:
            raise TypeError("token_seed must be an int (not bool)")
        if not 0 <= token_seed <= _MAX_TOKEN_SEED:
            raise ValueError("token_seed must be in the unsigned 64-bit range")

        payload = (
            weight_digest
            + prev_adapter_hash
            + token_seed.to_bytes(_TOKEN_SEED_BYTES, "big", signed=False)
        )
        h = _hmac_bytes(self.master_key, payload)
        return int.from_bytes(h[:4], "big") % self.pool_size

    def validate_for_layer(self, in_features: int, out_features: int, rank: int) -> None:
        """Validate key tensor metadata once, before attaching it to a layer."""
        for name, actual, expected in (
            ("in_features", self.in_features, in_features),
            ("out_features", self.out_features, out_features),
            ("rank", self.rank, rank),
        ):
            if positive_int(f"key.{name}", actual) != expected:
                raise ValueError(f"key.{name} must match layer {name} ({expected})")
        pool = positive_int("key.pool_size", self.pool_size)
        if type(self.master_key) is not bytes:
            raise TypeError("key.master_key must be bytes")
        if not self.master_key:
            raise ValueError("key.master_key must not be empty")
        if type(self.layer_id) is not str:
            raise TypeError("key.layer_id must be str")
        if not self.layer_id:
            raise ValueError("key.layer_id must not be empty")
        self.layer_id.encode("utf-8")
        float_tensor("key.Q0", self.Q0, shape=(rank, rank))
        device, dtype = self.Q0.device, self.Q0.dtype
        for name, value, size in (
            ("perm1", self.perm1, in_features),
            ("perm2", self.perm2, out_features),
            ("inv_perm2", self.inv_perm2, out_features),
        ):
            validate_index_tensor(f"key.{name}", value, size, device)
        if not torch.equal(self.inv_perm2[self.perm2], torch.arange(out_features, device=device)):
            raise ValueError("key.inv_perm2 must be the inverse of key.perm2")
        for name, value, shape in (
            ("signs1", self.signs1, (in_features,)),
            ("signs2", self.signs2, (out_features,)),
            ("q_pool", self.q_pool, (pool, rank, rank)),
            ("out_sign_pool", self.out_sign_pool, (pool, out_features)),
        ):
            float_tensor(f"key.{name}", value, shape=shape, dtype=dtype, device=device)
        float_tensor(
            "key.probe_v", self.probe_v, shape=(in_features,),
            dtype=torch.float32, device=device,
        )

    def to(
        self,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "BasisShieldV2Key":
        dev = torch.device(device) if device is not None else self.Q0.device
        dt = dtype if dtype is not None else self.Q0.dtype
        return BasisShieldV2Key(
            master_key=self.master_key,
            layer_id=self.layer_id,
            in_features=self.in_features,
            out_features=self.out_features,
            rank=self.rank,
            perm1=self.perm1.to(dev),
            signs1=self.signs1.to(device=dev, dtype=dt),
            perm2=self.perm2.to(dev),
            inv_perm2=self.inv_perm2.to(dev),
            signs2=self.signs2.to(device=dev, dtype=dt),
            Q0=self.Q0.to(device=dev, dtype=dt),
            probe_v=self.probe_v.to(device=dev, dtype=torch.float32),
            q_pool=self.q_pool.to(device=dev, dtype=dt),
            out_sign_pool=self.out_sign_pool.to(device=dev, dtype=dt),
            expected_weight_digest=self.expected_weight_digest,
            pool_size=self.pool_size,
        )


class ShieldedRMSNorm(nn.Module):
    """Fused RMSNorm operating directly in the P2-permuted basis.

    Eliminates plain-basis intermediate tensors before the non-linearity,
    closing the linear Oracle Limit attack vector.
    """

    def __init__(
        self,
        base_norm: nn.Module,
        perm2: Tensor,
        inv_perm2: Tensor,
        signs2: Tensor,
    ) -> None:
        super().__init__()
        self.eps = positive_fp32(
            "norm eps", getattr(base_norm, "variance_epsilon", getattr(base_norm, "eps", 1e-6))
        )
        weight = getattr(base_norm, "weight", None)
        float_tensor("base_norm.weight", weight, ndim=1)
        size = weight.shape[0]
        validate_index_tensor("perm2", perm2, size, weight.device)
        validate_index_tensor("inv_perm2", inv_perm2, size, weight.device)
        if not torch.equal(inv_perm2[perm2], torch.arange(size, device=weight.device)):
            raise ValueError("inv_perm2 must be the inverse of perm2")
        float_tensor("signs2", signs2, shape=(size,), device=weight.device)
        with torch.no_grad():
            gamma_perm = weight.detach()[perm2] * signs2.to(weight.dtype)
            require_finite("gamma_perm", gamma_perm)
        self.gamma_perm = nn.Parameter(gamma_perm, requires_grad=False)
        self.register_buffer("inv_perm2", inv_perm2, persistent=False)

    def forward(self, x_perm: Tensor) -> Tensor:
        input_dtype = x_perm.dtype
        x_f32 = x_perm.to(torch.float32)
        variance = x_f32.pow(2).mean(-1, keepdim=True)
        normed_perm = (x_f32 * torch.rsqrt(variance + self.eps)).to(input_dtype) * self.gamma_perm
        # Unpermute only AFTER the non-linear RMSNorm
        return normed_perm[..., self.inv_perm2]


class BasisShieldLoRAV2(nn.Module):
    """BasisShieldLoRA v2 with weight-bound hash chain and Cayley O(r) masking."""

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int,
        lora_alpha: float = 16.0,
        key: Optional[BasisShieldV2Key] = None,
        lora_dtype: torch.dtype = torch.float32,
        fuse_p2_externally: bool = False,
        eps_digest: float = 1e-3,
        *,
        use_native_extension: bool = True,
    ) -> None:
        super().__init__()
        validate_linear(base_linear)
        positive_int("rank", rank)
        finite_real("lora_alpha", lora_alpha)
        float_dtype("lora_dtype", lora_dtype)
        positive_fp32("eps_digest", eps_digest)
        if type(use_native_extension) is not bool:
            raise TypeError("use_native_extension must be a bool")
        if key is not None:
            if not isinstance(key, BasisShieldV2Key):
                raise TypeError("key must be a BasisShieldV2Key")
            key.validate_for_layer(base_linear.in_features, base_linear.out_features, rank)
        self.base_linear = base_linear
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / rank
        self.fuse_p2_externally = fuse_p2_externally
        self.eps_digest = eps_digest
        self.use_native_extension = use_native_extension

        self._shield_key: Optional[BasisShieldV2Key] = key
        self._previous_link: Optional[PreviousLayerLink] = None
        self._step_counter: int = 0

        # Compute initial live digest strictly from actual base_linear.weight values
        # so substituting the weight file on disk before startup also breaks H_{l,t}.
        if key is not None:
            weight_digest = compute_weight_digest(
                self.base_linear.weight, key.probe_v, eps=self.eps_digest
            )
            self._weight_digest_cache = (self.base_linear.weight._version, weight_digest)
        else:
            self._weight_digest_cache = (-1, b"\x00" * _SHA256_DIGEST_SIZE)

        device = base_linear.weight.device
        self.A_prime = nn.Parameter(
            torch.zeros((self.in_features, rank), device=device, dtype=lora_dtype)
        )
        self.B_prime = nn.Parameter(
            torch.zeros((rank, self.out_features), device=device, dtype=lora_dtype)
        )

    def _validate_binding_tensors(self, key: BasisShieldV2Key) -> None:
        """Check the materialized checkpoint before publishing bound state."""
        validate_linear(self.base_linear)
        positive_fp32("eps_digest", self.eps_digest)
        finite_real("lora_alpha", self.lora_alpha)
        if (self.base_linear.in_features, self.base_linear.out_features) != (
            self.in_features, self.out_features
        ):
            raise ValueError("base_linear dimensions must match the v2 layer")
        if not isinstance(key, BasisShieldV2Key):
            raise TypeError("key must be a BasisShieldV2Key")
        key.validate_for_layer(self.in_features, self.out_features, self.rank)
        float_tensor(
            "A_prime", self.A_prime, shape=(self.in_features, self.rank),
            device=self.base_linear.weight.device,
        )
        float_tensor(
            "B_prime", self.B_prime, shape=(self.rank, self.out_features),
            dtype=self.A_prime.dtype, device=self.base_linear.weight.device,
        )

    @classmethod
    def from_plain_lora(
        cls,
        base_linear: nn.Linear,
        A: Tensor,
        B: Tensor,
        key: BasisShieldV2Key,
        lora_alpha: float = 16.0,
        lora_dtype: torch.dtype = torch.float32,
        fuse_p2_externally: bool = False,
        bind_key: bool = True,
    ) -> "BasisShieldLoRAV2":
        if not isinstance(base_linear, nn.Linear):
            raise TypeError("base_linear must be an nn.Linear")
        float_tensor("A", A, ndim=2, finite=False)
        rank = A.shape[1]
        float_tensor("A", A, shape=(base_linear.in_features, rank))
        float_tensor("B", B, shape=(rank, base_linear.out_features))
        module = cls(
            base_linear=base_linear,
            rank=rank,
            lora_alpha=lora_alpha,
            key=key if bind_key else None,
            lora_dtype=lora_dtype,
            fuse_p2_externally=fuse_p2_externally,
        )
        if not bind_key:
            if not isinstance(key, BasisShieldV2Key):
                raise TypeError("key must be a BasisShieldV2Key")
            key.validate_for_layer(module.in_features, module.out_features, module.rank)
        with torch.no_grad():
            dev = base_linear.weight.device
            k = key.to(device=dev, dtype=lora_dtype)
            a = A.to(device=dev, dtype=lora_dtype)
            b = B.to(device=dev, dtype=lora_dtype)
            require_finite("A after lora_dtype conversion", a)
            require_finite("B after lora_dtype conversion", b)
            a_perm = a[k.perm1] * k.signs1.unsqueeze(1)
            b_rot = k.Q0.T @ b
            b_prime = b_rot[:, k.perm2] * k.signs2.unsqueeze(0)
            a_prime = a_perm @ k.Q0
            require_finite("A_prime after conversion", a_prime)
            require_finite("B_prime after conversion", b_prime)
            module.A_prime.copy_(a_prime)
            module.B_prime.copy_(b_prime)

        module.bind_weights(key)
        return module

    def bind_weights(
        self,
        key: BasisShieldV2Key,
        prev_layer: Optional["BasisShieldLoRAV2"] = None,
    ) -> None:
        """Bind a private candidate after checkpoint load, in layer order.

        A predecessor is used only to capture metadata, never kept as a child
        module. Keys and derived link metadata are not checkpoint parameters;
        explicitly bind again after a fresh load, before publishing a snapshot.
        """
        self._validate_binding_tensors(key)
        previous_link = None
        if prev_layer is not None:
            if not isinstance(prev_layer, BasisShieldLoRAV2):
                raise TypeError("prev_layer must be a BasisShieldLoRAV2")
            if prev_layer is self or prev_layer._shield_key is None:
                raise ValueError("prev_layer must be a different, bound layer")
            previous_link = PreviousLayerLink(
                layer_id=prev_layer._shield_key.layer_id,
                adapter_hash=compute_adapter_hash(prev_layer.A_prime, prev_layer.B_prime),
            )
        version = self.base_linear.weight._version
        digest = compute_weight_digest(
            self.base_linear.weight, key.probe_v, eps=self.eps_digest
        )

        # All computations that might fail are above. Rebind is for unpublished
        # candidates only; publication swaps the complete snapshot instead.
        key.expected_weight_digest = digest
        self._shield_key = key
        self._weight_digest_cache = (version, digest)
        self._previous_link = previous_link

    @property
    def previous_link(self) -> Optional[PreviousLayerLink]:
        """Captured predecessor metadata; not an nn.Module or serialization edge."""
        return self._previous_link

    @property
    def _live_weight_digest(self) -> bytes:
        return self._weight_digest_cache[1]

    def _get_live_digest(self, key: BasisShieldV2Key) -> bytes:
        cur_ver = self.base_linear.weight._version
        cached_version, digest = self._weight_digest_cache
        if cur_ver != cached_version:
            digest = compute_weight_digest(
                self.base_linear.weight, key.probe_v, eps=self.eps_digest
            )
            # Keep version and digest in the same immutable record.
            self._weight_digest_cache = (cur_ver, digest)
        return digest

    def _compute_indices(
        self, key: BasisShieldV2Key, token_seed: int
    ) -> Tuple[int, int]:
        expected_digest = key.expected_weight_digest or self._live_weight_digest
        live_digest = self._get_live_digest(key)
        previous_link = self._previous_link
        previous_hash = (
            previous_link.adapter_hash if previous_link else b"\x00" * _SHA256_DIGEST_SIZE
        )
        idx_in = key.derive_chain_index(
            expected_digest, previous_hash, token_seed
        )
        idx_out = key.derive_chain_index(
            live_digest, previous_hash, token_seed
        )
        return idx_in, idx_out

    def _position_seed(
        self,
        token_seed: Optional[int],
        context: Optional[InferenceContext],
    ) -> int:
        if context is not None:
            if token_seed is not None:
                raise ValueError("pass either context or token_seed, not both")
            if not isinstance(context, InferenceContext):
                raise TypeError("context must be an InferenceContext")
            return context.token_seed
        if token_seed is not None:
            return token_seed

        # Compatibility for the mutable research runner. Serving must always
        # supply an explicit request context and never use this counter.
        self._step_counter += 1
        return self._step_counter

    def forward_perm(
        self,
        x: Tensor,
        key: Optional[BasisShieldV2Key] = None,
        token_seed: Optional[int] = None,
        *,
        context: Optional[InferenceContext] = None,
    ) -> Tensor:
        """Return (x W_base + lora) still in the P2-permuted basis for ShieldedRMSNorm."""
        active_key = key if key is not None else self._shield_key
        if active_key is None:
            raise RuntimeError("BasisShieldLoRAV2 requires a BasisShieldV2Key")

        t_seed = self._position_seed(token_seed, context)

        lora_dtype = self.A_prime.dtype
        if active_key.Q0.device != x.device or active_key.Q0.dtype != lora_dtype:
            active_key = active_key.to(device=x.device, dtype=lora_dtype)

        idx_in, idx_out = self._compute_indices(active_key, t_seed)
        q_in = active_key.q_pool[idx_in]
        q_out = active_key.q_pool[idx_out]

        base_out = self.base_linear(x)
        base_perm = base_out[..., active_key.perm2] * active_key.signs2.to(base_out.dtype)

        x_lora = x if x.dtype == lora_dtype else x.to(lora_dtype)
        x_perm = x_lora[..., active_key.perm1] * active_key.signs1
        h0 = x_perm @ self.A_prime
        h_dyn = h0 @ q_in
        h_unmasked = h_dyn @ q_out.T
        out_perm = (h_unmasked @ self.B_prime) * self.scaling

        # Hash-bound sign mask: cancels to +1 when idx_in == idx_out, scrambles on tamper
        sign_mismatch = active_key.out_sign_pool[idx_in] * active_key.out_sign_pool[idx_out]
        total_perm = (base_perm.to(lora_dtype) + out_perm) * sign_mismatch
        return total_perm.to(base_out.dtype)

    def forward(
        self,
        x: Tensor,
        key: Optional[BasisShieldV2Key] = None,
        token_seed: Optional[int] = None,
        *,
        context: Optional[InferenceContext] = None,
    ) -> Tensor:
        active_key = key if key is not None else self._shield_key
        if active_key is None:
            raise RuntimeError("BasisShieldLoRAV2 requires a BasisShieldV2Key")

        if self.fuse_p2_externally:
            return self.forward_perm(x, key=active_key, token_seed=token_seed, context=context)

        t_seed = self._position_seed(token_seed, context)

        lora_dtype = self.A_prime.dtype
        if active_key.Q0.device != x.device or active_key.Q0.dtype != lora_dtype:
            active_key = active_key.to(device=x.device, dtype=lora_dtype)

        idx_in, idx_out = self._compute_indices(active_key, t_seed)
        q_in = active_key.q_pool[idx_in]
        q_out = active_key.q_pool[idx_out]

        base_out = self.base_linear(x)
        x_lora = x if x.dtype == lora_dtype else x.to(lora_dtype)

        ext = load_native_extension() if self.use_native_extension and x_lora.device.type == "cpu" else None
        if ext is not None:
            out_perm = ext.shielded_lora_perm_forward(
                x_lora,
                active_key.perm1,
                active_key.signs1,
                self.A_prime,
                q_in,
                q_out,
                self.B_prime,
                self.scaling,
            )
        else:
            x_perm = x_lora[..., active_key.perm1] * active_key.signs1
            h0 = x_perm @ self.A_prime
            h_dyn = h0 @ q_in
            h_unmasked = h_dyn @ q_out.T
            out_perm = (h_unmasked @ self.B_prime) * self.scaling

        # Hash-bound sign mask: +1 when W_base intact, destructive when tampered
        sign_mismatch = active_key.out_sign_pool[idx_in] * active_key.out_sign_pool[idx_out]
        lora_out = (out_perm * active_key.signs2)[..., active_key.inv_perm2]
        # Couple mismatch into the full output so tampering breaks the residual stream
        return (
            (base_out.to(lora_dtype) + lora_out) * sign_mismatch[..., active_key.inv_perm2]
        ).to(base_out.dtype)


def inject_basis_shield_v2(
    model: nn.Module,
    secret: Union[str, bytes],
    rank: int = 8,
    lora_alpha: float = 16.0,
    target_modules: Sequence[str] = ("q_proj", "v_proj", "o_proj", "down_proj"),
    lora_dtype: torch.dtype = torch.float32,
    name_filter: Optional[Callable[[str], bool]] = None,
) -> Tuple[nn.Module, Dict[str, BasisShieldV2Key]]:
    """Inject BasisShieldLoRAV2 with cascading hash-chain across layers."""
    target_set = set(target_modules)
    keys: Dict[str, BasisShieldV2Key] = {}
    prev_shield: Optional[BasisShieldLoRAV2] = None

    def _recurse(parent: nn.Module, prefix: str) -> None:
        nonlocal prev_shield
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            is_plain_lora = (
                hasattr(child, "base_linear")
                and hasattr(child, "A")
                and hasattr(child, "B")
            )
            if (isinstance(child, nn.Linear) or is_plain_lora) and child_name in target_set:
                if name_filter is not None and not name_filter(full_name):
                    continue
                if is_plain_lora:
                    base_lin = child.base_linear
                    A = child.A.detach()
                    B = child.B.detach()
                    alpha = child.lora_alpha
                    r = child.rank
                else:
                    base_lin = child
                    dev = base_lin.weight.device
                    A = torch.empty((base_lin.in_features, rank), device=dev, dtype=lora_dtype)
                    nn.init.kaiming_uniform_(A, a=math.sqrt(5))
                    B = torch.zeros((rank, base_lin.out_features), device=dev, dtype=lora_dtype)
                    alpha = lora_alpha
                    r = rank

                for p in base_lin.parameters():
                    p.requires_grad_(False)

                key = BasisShieldV2Key.from_secret(
                    secret=secret,
                    layer_id=full_name,
                    in_features=base_lin.in_features,
                    out_features=base_lin.out_features,
                    rank=r,
                    device=base_lin.weight.device,
                    dtype=lora_dtype,
                )
                shield = BasisShieldLoRAV2.from_plain_lora(
                    base_linear=base_lin,
                    A=A,
                    B=B,
                    key=key,
                    lora_alpha=alpha,
                    lora_dtype=lora_dtype,
                    bind_key=True,
                )
                shield.bind_weights(key, prev_layer=prev_shield)
                prev_shield = shield
                keys[full_name] = key
                setattr(parent, child_name, shield)
            elif not isinstance(child, BasisShieldLoRAV2):
                _recurse(child, full_name)

    _recurse(model, "")
    return model, keys
