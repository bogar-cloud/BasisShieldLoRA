"""Batch-one Qwen2 causal inference over the verified native arena.

CPU inference runs C++ numerical primitives over host NumPy activations.
The optional CUDA graph keeps intermediates and the KV cache on the device;
NumPy arrays are used only at its input and result boundary.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import _core
from .native_runtime import Linear, NativeRuntime, RMSNorm
from .qwen2_config import validate_qwen2_arena, validate_qwen2_config

_FP32 = np.dtype(np.float32)
_DEFAULT_EOS = object()
_MAX_LOGIT_ELEMENTS = 1 << 27
_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class Qwen2Output:
    """Full causal logits with dimensions [batch=1, tokens, vocabulary]."""

    logits: np.ndarray


@dataclass(frozen=True)
class _Block:
    input_norm: RMSNorm
    post_norm: RMSNorm
    q: Linear
    k: Linear
    v: Linear
    o: Linear
    gate: Linear
    up: Linear
    down: Linear


class Qwen2CausalLM:
    """Native greedy Qwen2 profile using integer token IDs (batch size one)."""

    def __init__(self, runtime: NativeRuntime, config: dict):
        config = validate_qwen2_config(config)
        validate_qwen2_arena(config, runtime.manifest)
        self._runtime = runtime
        self._vocab = config["vocab_size"]
        self._heads = config["num_attention_heads"]
        self._kv_heads = config["num_key_value_heads"]
        self._hidden = config["hidden_size"]
        self._head_dim = self._hidden // self._heads
        self._positions = config["max_position_embeddings"]
        self._theta = config["rope_theta"]
        self._eos = self._normalize_eos(config.get("eos_token_id"))
        self._cuda_model = None
        if runtime.device != "cpu":
            slots = {config[name] for name in ("embedding_slot", "norm_slot", "lm_head_slot")}
            for layer in config["layers"]:
                slots.update((layer["input_norm"], layer["post_attention_norm"]))
                for name in _PROJECTIONS:
                    spec = layer[name]
                    slots.add(spec["weight_slot"])
                    if spec["bias_slot"] is not None:
                        slots.add(spec["bias_slot"])
            self._cuda_model = runtime._bind_cuda_qwen2(config, slots)
            return

        eps = config["rms_norm_eps"]

        def projection(layer: dict, name: str) -> Linear:
            slots = layer[name]
            return runtime.linear(slots["weight_slot"], slots["bias_slot"])

        # Keep the arena dtype for the table; widen only the selected rows.
        self._embedding = runtime.tensor(config["embedding_slot"])
        self._norm = runtime.rmsnorm(config["norm_slot"], eps)
        self._head = runtime.linear(config["lm_head_slot"])
        self._layers = tuple(
            _Block(
                runtime.rmsnorm(layer["input_norm"], eps),
                runtime.rmsnorm(layer["post_attention_norm"], eps),
                *(projection(layer, name) for name in _PROJECTIONS),
            )
            for layer in config["layers"]
        )

    @property
    def device(self) -> str:
        """Device selected for the complete Qwen2 graph and its KV cache."""
        return self._runtime.device

    def _normalize_eos(self, value) -> tuple[int, ...]:
        if value is None:
            return ()
        if isinstance(value, (tuple, list)):
            values = tuple(value)
        else:
            values = (value,)
        if any(
            isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer))
            or not 0 <= int(item) < self._vocab
            for item in values
        ):
            raise ValueError("eos_token_id must contain integer vocabulary IDs")
        return tuple(sorted({int(item) for item in values}))

    def _input(self, input_ids) -> np.ndarray:
        # np.asarray can coerce a mixture of Python bools and ints into ints.
        # Check Python sequences up front; ndarrays are validated by dtype below.
        if isinstance(input_ids, (list, tuple)):
            rows = input_ids if input_ids and isinstance(input_ids[0], (list, tuple)) else (input_ids,)
            if any(
                not isinstance(row, (list, tuple)) or any(
                    isinstance(token, (bool, np.bool_)) or not isinstance(token, (int, np.integer))
                    for token in row
                )
                for row in rows
            ):
                raise ValueError("input_ids must contain integer vocabulary IDs")
        ids = np.asarray(input_ids)
        if ids.ndim == 2 and ids.shape[0] == 1:
            ids = ids[0]
        if ids.ndim != 1 or ids.size == 0:
            raise ValueError("input_ids must be nonempty with shape [tokens] or [1, tokens]")
        if ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= self._vocab):
            raise ValueError("input_ids must contain integer vocabulary IDs")
        if ids.size > self._positions:
            raise ValueError("input_ids exceeds max_position_embeddings")
        # Own inputs independently of mutable caller arrays throughout generation.
        return np.array(ids, dtype=np.int64, order="C", copy=True)

    def _cache(self, capacity: int):
        return _core.Qwen2KVCache(
            len(self._layers), capacity, self._kv_heads, self._head_dim
        )

    def _step(self, tokens: np.ndarray, cache, context, *, last_only: bool) -> np.ndarray:
        steps = tokens.size
        start = context.step
        state = np.ascontiguousarray(self._embedding[tokens], dtype=_FP32)
        for i, block in enumerate(self._layers):
            normalized = block.input_norm(state)
            q = _core.qwen2_rope(
                block.q(normalized).reshape(steps, self._heads, self._head_dim),
                start, self._theta,
            )
            k = _core.qwen2_rope(
                block.k(normalized).reshape(steps, self._kv_heads, self._head_dim),
                start, self._theta,
            )
            v = block.v(normalized).reshape(steps, self._kv_heads, self._head_dim)
            all_k, all_v = cache.append(i, start, k, v)
            mixed = _core.qwen2_gqa(q, all_k, all_v, start)
            state += block.o(mixed.reshape(steps, self._hidden))
            normalized = block.post_norm(state)
            state += block.down(_core.qwen2_swiglu(block.gate(normalized), block.up(normalized)))

        final_state = state[-1:] if last_only else state
        logits = self._head(self._norm(final_state))
        if not np.isfinite(logits).all():
            raise ValueError("Qwen2 forward produced non-finite logits")
        return logits

    def forward(self, input_ids) -> Qwen2Output:
        """Compute logits for all positions with a fresh causal cache."""
        ids = self._input(input_ids)
        if ids.size * self._vocab > _MAX_LOGIT_ELEMENTS:
            raise ValueError("Qwen2 forward would allocate too many logit elements")
        if self._cuda_model is not None:
            logits = self._cuda_model.forward(ids)
        else:
            context = _core.TokenStepContext()
            logits = self._step(ids, self._cache(ids.size), context, last_only=False)
        return Qwen2Output(logits[None, :, :])

    def __call__(self, input_ids) -> Qwen2Output:
        return self.forward(input_ids)

    def generate(
        self,
        input_ids,
        *,
        max_new_tokens: int = 1,
        do_sample: bool = False,
        eos_token_id=_DEFAULT_EOS,
    ) -> np.ndarray:
        """Return [1, tokens] using one prefill and subsequent cached greedy steps."""
        ids = self._input(input_ids)
        if do_sample is not False:
            raise ValueError("native Qwen2 supports greedy decoding only (do_sample=False)")
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")
        if ids.size + max_new_tokens > self._positions:
            raise ValueError("generation would exceed max_position_embeddings")
        eos = self._eos if eos_token_id is _DEFAULT_EOS else self._normalize_eos(eos_token_id)
        if max_new_tokens == 0:
            return ids.reshape(1, -1)
        if self._cuda_model is not None:
            return self._cuda_model.generate(ids, max_new_tokens, eos)

        # The last prediction is returned but need not itself enter the KV cache.
        cache = self._cache(ids.size + max_new_tokens - 1)
        context = _core.TokenStepContext()

        def last_logits(tokens: np.ndarray) -> np.ndarray:
            nonlocal context
            logits = self._step(tokens, cache, context, last_only=True)[0]
            context = context.advance(tokens.size)
            return logits

        return _core.qwen2_greedy_decode(ids, max_new_tokens, self._vocab, eos, last_logits)
