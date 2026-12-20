#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace shieldtorch::cuda_qwen2 {

// Device-resident, row-major FP32 activations. The owner establishes tensor
// shape/capacity, current device and valid token/position IDs. Calls enqueue
// into the supplied stream; only launch errors are reported synchronously.
void rope(float* q, float* k, int rows, int heads, int kv_heads, int head_dim,
          int start, const float* inverse_freq, cudaStream_t stream,
          const int* row_positions = nullptr);

// Append this chunk at start in the two [capacity, kv_heads, head_dim]
// caches, then attend only to causal positions. Output may not alias inputs;
// the caller keeps the cache and all intermediates alive until stream completion.
// The optional prefill map stores the prompt rows in physical order. Query
// positions use that order for the prefill only; logical_to_physical is retained
// for decoding so that causal access and reduction order stay logical.
void attention(const float* q, const float* k, const float* v,
               float* key_cache, float* value_cache, float* out,
               int rows, int heads, int kv_heads, int head_dim, int start,
               cudaStream_t stream, const int* row_positions = nullptr,
               const int* logical_to_physical = nullptr, int prefill_rows = 0);
void embedding(const std::int64_t* ids, const void* weight, bool fp16, float* out,
               int rows, int width, cudaStream_t stream);
void residual(float* state, const float* update, std::size_t count, cudaStream_t stream);
void swiglu(float* gate, const float* up, std::size_t count, cudaStream_t stream);
void rmsnorm(const float* x, const void* weight, bool fp16, float* out,
             int rows, int width, float eps, cudaStream_t stream);
void narrow(const float* x, void* out, std::size_t count, cudaStream_t stream);
void bias(float* x, const void* values, bool fp16, std::size_t count, int width,
          cudaStream_t stream);

// First vocabulary index wins ties. A non-finite value anywhere sets the
// device result to -1 rather than silently ignoring invalid model output.
void argmax(const float* logits, int vocab, std::int64_t* result, cudaStream_t stream);
// The packed LM head writes physical columns. Equal logits select the smallest
// logical ID; physical_result feeds the next device embedding directly.
void mapped_argmax(const float* logits, int vocab, const int* physical_to_logical,
                   std::int64_t* logical_result, std::int64_t* physical_result, cudaStream_t stream);

}  // namespace shieldtorch::cuda_qwen2
