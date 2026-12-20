"""Opt-in adapters for the existing BasisShieldLoRA v2 layers.

The facade leaves the ordinary PyTorch constructors unchanged. The layers
below use the v2 implementation as-is: they do not consume bundle manifests,
session counters, or role-validation results implicitly.
"""

from experiments.v2_hash_chain.shield_v2 import (
    BasisShieldLoRAV2 as _BasisShieldLoRAV2,
    ShieldedRMSNorm as _V2ShieldedRMSNorm,
)

__all__ = ["ShieldedLinear", "ShieldedRMSNorm"]


class ShieldedLinear(_BasisShieldLoRAV2):
    """Opt-in v2 linear adapter around an existing :class:`torch.nn.Linear`.

    The inherited constructor and ``from_plain_lora`` factory use the same
    arguments as BasisShieldLoRAV2. They are not substitutes for the ordinary
    ``Linear(in_features, out_features)`` constructor.
    """


class ShieldedRMSNorm(_V2ShieldedRMSNorm):
    """Opt-in v2 RMSNorm for an already permuted input.

    Supply the existing norm and its explicit permutation tensors as in the
    v2 API. Use ``shieldtorch.nn.RMSNorm`` for an ordinary, unpermuted input.
    """
