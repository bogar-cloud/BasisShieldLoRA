"""Batch-one Qwen2 causal inference over the verified native arena.

CPU inference runs C++ numerical primitives over host NumPy activations.
The optional CUDA graph keeps intermediates and the KV cache on the device;
NumPy arrays are used only at its input and result boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from . import _core
from .native_runtime import Linear, NativeRuntime, RMSNorm
from .qwen2_config import validate_qwen2_arena, validate_qwen2_config

_FP32 = np.dtype(np.float32)
_DEFAULT_EOS = object()
_MAX_LOGIT_ELEMENTS = 1 << 27
_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_PROFILE_PHASES = ("prefill_start_ms", "prefill_ms", "decode_start_ms", "decode_ms", "ttft_ms")
_PROFILE_OFFSETS = ("prefill_start_ms", "decode_start_ms", "ttft_ms")


def _prefill_order(steps: int, seed: int | None) -> np.ndarray | None:
    """Return physical rows' original positions for this opt-in session."""
    if seed is None:
        return None
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("prefill_seed must be None or an unsigned 64-bit integer")
    # This is a layout permutation, not a cryptographic operation. A local
    # generator keeps sessions independent of other NumPy users.
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.permutation(np.arange(steps, dtype=np.int64))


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

    def __init__(self, runtime: NativeRuntime, config: dict, *, _vocab_map: np.ndarray | None = None):
        config = validate_qwen2_config(config)
        validate_qwen2_arena(config, runtime.manifest)
        self._runtime = runtime
        self._vocab = config["vocab_size"]
        if ("vocab_layout" in config) != (_vocab_map is not None):
            raise ValueError("vocab_layout requires a verified vocabulary mapping")
        self._heads = config["num_attention_heads"]
        self._kv_heads = config["num_key_value_heads"]
        self._hidden = config["hidden_size"]
        self._num_layers = len(config["layers"])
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
            self._cuda_model = runtime._bind_cuda_qwen2(config, slots, _vocab_map)
            return

        # The private CPU layout owns its map in C++. The CUDA owner keeps
        # its own device-side layout, and unpermuted bundles skip both.
        self._vocab_layout = (
            None if _vocab_map is None else _core._Qwen2VocabularyLayout(_vocab_map, self._vocab)
        )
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

    @property
    def vocab_size(self) -> int:
        """Size of the public, logical vocabulary."""
        return self._vocab

    @property
    def max_position_embeddings(self) -> int:
        """Maximum logical sequence length defined by the verified graph."""
        return self._positions

    @property
    def eos_token_ids(self) -> tuple[int, ...]:
        """Distinct logical EOS IDs declared by the verified graph."""
        return self._eos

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

    def _step(
        self, tokens: np.ndarray, cache, context, *, last_only: bool,
        key_positions: np.ndarray | None = None,
    ) -> np.ndarray:
        steps = tokens.size
        start = context.step
        if key_positions is None:
            row_positions = None
        else:
            row_positions = key_positions[start : start + steps]
            if start == 0:
                # Only prefill rows are shuffled. Decode appends in physical
                # tail order, which equals original position after the prefix.
                tokens = tokens[row_positions]
        if self._vocab_layout is not None:
            tokens = self._vocab_layout.map_ids(tokens)
        state = np.ascontiguousarray(self._embedding[tokens], dtype=_FP32)
        for i, block in enumerate(self._layers):
            normalized = block.input_norm(state)
            q = block.q(normalized).reshape(steps, self._heads, self._head_dim)
            k = block.k(normalized).reshape(steps, self._kv_heads, self._head_dim)
            if row_positions is None:
                q = _core.qwen2_rope(q, start, self._theta)
                k = _core.qwen2_rope(k, start, self._theta)
            else:
                q = _core.qwen2_rope_positions(q, row_positions, self._theta)
                k = _core.qwen2_rope_positions(k, row_positions, self._theta)
            v = block.v(normalized).reshape(steps, self._kv_heads, self._head_dim)
            all_k, all_v = cache.append(i, start, k, v)
            if row_positions is None:
                mixed = _core.qwen2_gqa(q, all_k, all_v, start)
            else:
                mixed = _core.qwen2_gqa_positions(
                    q, all_k, all_v, row_positions, key_positions[: start + steps],
                )
            state += block.o(mixed.reshape(steps, self._hidden))
            normalized = block.post_norm(state)
            state += block.down(_core.qwen2_swiglu(block.gate(normalized), block.up(normalized)))

        if row_positions is None:
            final_state = state[-1:] if last_only else state
        elif last_only:
            row = int(np.argmax(row_positions))
            final_state = state[row : row + 1]
        else:
            final_state = state[np.argsort(row_positions)]
        logits = self._head(self._norm(final_state))
        if not np.isfinite(logits).all():
            raise ValueError("Qwen2 forward produced non-finite logits")
        if self._vocab_layout is not None:
            # Keep public columns in logical order, including for CPU greedy
            # selection (ties must favor the lowest original vocabulary ID).
            logits = self._vocab_layout.restore_logits(logits)
        return logits

    def forward(self, input_ids, *, prefill_seed: int | None = None) -> Qwen2Output:
        """Compute logical-order logits; optionally shuffle physical prefill rows."""
        ids = self._input(input_ids)
        if ids.size * self._vocab > _MAX_LOGIT_ELEMENTS:
            raise ValueError("Qwen2 forward would allocate too many logit elements")
        order = _prefill_order(ids.size, prefill_seed)
        if self._cuda_model is not None:
            logits = self._cuda_model.forward(ids) if order is None else self._cuda_model.forward(ids, order)
        else:
            context = _core.TokenStepContext()
            logits = self._step(ids, self._cache(ids.size), context, last_only=False, key_positions=order)
        return Qwen2Output(logits[None, :, :])

    def __call__(self, input_ids, *, prefill_seed: int | None = None) -> Qwen2Output:
        return self.forward(input_ids, prefill_seed=prefill_seed)

    def _generation_inputs(self, input_ids, max_new_tokens, do_sample, eos_token_id, prefill_seed):
        ids = self._input(input_ids)
        if do_sample is not False:
            raise ValueError("native Qwen2 supports greedy decoding only (do_sample=False)")
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")
        if ids.size + max_new_tokens > self._positions:
            raise ValueError("generation would exceed max_position_embeddings")
        eos = self._eos if eos_token_id is _DEFAULT_EOS else self._normalize_eos(eos_token_id)
        order = _prefill_order(ids.size, prefill_seed)
        return ids, eos, order

    def _cpu_decode_args(self, ids, max_new_tokens, eos, order):
        # The last prediction is returned but need not itself enter the KV cache.
        capacity = ids.size + max_new_tokens - 1
        cache = self._cache(capacity)
        context = _core.TokenStepContext()
        key_positions = None
        if order is not None:
            key_positions = np.arange(capacity, dtype=np.int64)
            key_positions[:ids.size] = order

        def last_logits(tokens: np.ndarray) -> np.ndarray:
            nonlocal context
            logits = self._step(
                tokens, cache, context, last_only=True, key_positions=key_positions,
            )[0]
            context = context.advance(tokens.size)
            return logits

        return ids, max_new_tokens, self._vocab, eos, last_logits

    def generate(
        self,
        input_ids,
        *,
        max_new_tokens: int = 1,
        do_sample: bool = False,
        eos_token_id=_DEFAULT_EOS,
        prefill_seed: int | None = None,
    ) -> np.ndarray:
        """Return [1, tokens] using one prefill and subsequent cached greedy steps."""
        ids, eos, order = self._generation_inputs(
            input_ids, max_new_tokens, do_sample, eos_token_id, prefill_seed,
        )
        if max_new_tokens == 0:
            return ids.reshape(1, -1)
        if self._cuda_model is not None:
            if order is None:
                return self._cuda_model.generate(ids, max_new_tokens, eos)
            return self._cuda_model.generate(ids, max_new_tokens, eos, order)
        return _core.qwen2_greedy_decode(*self._cpu_decode_args(ids, max_new_tokens, eos, order))

    def generate_profiled(
        self,
        input_ids,
        *,
        max_new_tokens: int = 1,
        do_sample: bool = False,
        eos_token_id=_DEFAULT_EOS,
        prefill_seed: int | None = None,
    ) -> tuple[np.ndarray, dict[str, float | int | None]]:
        """Return the same IDs as generate(), with opt-in host timings.

        Offsets and TTFT are in milliseconds from entry to this method.
        Prefill starts when prompt processing begins and ends when the
        first selected ID is visible to the native host; CUDA includes the
        prompt upload and uses its existing selected-token synchronization.
        Decode ends when the last selected ID is visible, and is zero for
        first-token termination. TTFT is not browser response latency.
        KV bytes cover only the allocated FP32 K/V tensors at the requested
        capacity, not hardware memory usage or the rest of the workspace.
        A zero budget or an older native extension may not expose phase
        measurements; those fields are None rather than estimates.
        """
        started = perf_counter_ns()
        ids, eos, order = self._generation_inputs(
            input_ids, max_new_tokens, do_sample, eos_token_id, prefill_seed,
        )
        timings = dict.fromkeys(_PROFILE_PHASES)
        capacity = 0 if max_new_tokens == 0 else ids.size + max_new_tokens - 1
        if max_new_tokens == 0:
            output = ids.reshape(1, -1)
        else:
            if self._cuda_model is not None:
                args = (ids, max_new_tokens, eos) if order is None else (ids, max_new_tokens, eos, order)
                generate = self._cuda_model.generate
                profiled = getattr(self._cuda_model, "generate_profiled", None)
            else:
                args = self._cpu_decode_args(ids, max_new_tokens, eos, order)
                generate = _core.qwen2_greedy_decode
                profiled = getattr(_core, "qwen2_greedy_decode_profiled", None)
            if profiled is None:
                output = generate(*args)
            else:
                native_offset_ms = (perf_counter_ns() - started) / 1e6
                output, native = profiled(*args)
                for name in _PROFILE_PHASES:
                    value = native[name]
                    timings[name] = (
                        value + native_offset_ms if value is not None and name in _PROFILE_OFFSETS else value
                    )
        timings["generation_ms"] = (perf_counter_ns() - started) / 1e6
        timings["kv_cache_bytes"] = 2 * self._num_layers * capacity * self._kv_heads * self._head_dim * 4
        return output, timings
