#include "include/shieldtorch/cuda_qwen2_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace shieldtorch::cuda_qwen2 {
namespace {

constexpr unsigned kWarp = 32;
constexpr unsigned kMask = 0xffffffffU;
constexpr unsigned kThreads = 256;
constexpr unsigned kAttnThreads = 128;
constexpr unsigned kAttentionTile = 32;
constexpr unsigned kMaxBlocks = 16384;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

unsigned grid_for(std::size_t n, unsigned grain) {
    return static_cast<unsigned>(std::min<std::size_t>((n - 1) / grain + 1, kMaxBlocks));
}

__device__ float as_float(float value) { return value; }
__device__ float as_float(__half value) { return __half2float(value); }

__device__ float warp_sum(float value) {
    for (unsigned offset = kWarp / 2; offset; offset /= 2) {
        value += __shfl_xor_sync(kMask, value, offset);
    }
    return value;
}

__device__ float warp_max(float value) {
    for (unsigned offset = kWarp / 2; offset; offset /= 2) {
        value = fmaxf(value, __shfl_xor_sync(kMask, value, offset));
    }
    return value;
}

__device__ float block_reduce(float value, float* scratch, bool maximum) {
    const unsigned lane = threadIdx.x % kWarp;
    const unsigned warp = threadIdx.x / kWarp;
    const float partial = maximum ? warp_max(value) : warp_sum(value);
    if (!lane) {
        scratch[warp] = partial;
    }
    __syncthreads();
    if (warp == 0) {
        const float initial = maximum ? -CUDART_INF_F : 0.0F;
        const float input = lane < blockDim.x / kWarp ? scratch[lane] : initial;
        const float combined = maximum ? warp_max(input) : warp_sum(input);
        // Keep the result separate: warp 0 still needs the partials.
        if (!lane) {
            scratch[kThreads / kWarp] = combined;
        }
    }
    __syncthreads();
    const float result = scratch[kThreads / kWarp];
    __syncthreads();
    return result;
}

template <bool Shuffled>
__global__ void rotary(float* q, float* k, int rows, int heads, int kv_heads,
                       int width, int start, const float* inverse_freq, const int* row_positions) {
    const auto half = static_cast<unsigned>(width / 2);
    const auto all_heads = static_cast<unsigned>(heads + kv_heads);
    const std::size_t count = static_cast<std::size_t>(rows) * all_heads * half;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const auto channel = static_cast<unsigned>(i % half);
        const auto head = static_cast<unsigned>((i / half) % all_heads);
        const auto row = i / half / all_heads;
        auto* const base = head < static_cast<unsigned>(heads)
            ? q + (row * heads + head) * width
            : k + (row * kv_heads + head - heads) * width;
        float sine, cosine;
        const auto position = Shuffled ? static_cast<std::size_t>(row_positions[row])
                                       : static_cast<std::size_t>(start) + row;
        sincosf(static_cast<float>(position) * inverse_freq[channel], &sine, &cosine);
        const float a = base[channel];
        const float b = base[half + channel];
        base[channel] = a * cosine - b * sine;
        base[half + channel] = b * cosine + a * sine;
    }
}

__global__ void append_kv(float* key, float* value, const float* k, const float* v,
                          std::size_t count, std::size_t offset) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        key[offset + i] = k[i];
        value[offset + i] = v[i];
    }
}

// One CTA owns an entire (query token, query head) row and reduces a fixed
// tile of keys at a time. This avoids allocating scores or a causal mask of
// size tokens squared. K and V are never expanded across grouped heads.
template <bool SingleChannel, bool Shuffled>
__global__ void grouped_attention(const float* q, const float* k, const float* v,
                                  float* out, int rows, int heads, int kv_heads,
                                  int width, int start, const int* row_positions,
                                  const int* logical_to_physical, unsigned prefill_rows) {
    __shared__ float weight[kAttentionTile];
    __shared__ unsigned cache_row[kAttentionTile];
    __shared__ float previous_multiplier;
    __shared__ float normalizer;
    extern __shared__ float wide_accumulator[];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid % kWarp;
    const unsigned warp = tid / kWarp;
    const unsigned kv_stride = kv_heads * width;
    const unsigned group = heads / kv_heads;
    const auto count = static_cast<std::size_t>(rows) * heads;
    const float scale = rsqrtf(static_cast<float>(width));

    for (std::size_t row_head = blockIdx.x; row_head < count; row_head += gridDim.x) {
        const unsigned row = static_cast<unsigned>(row_head / heads);
        const unsigned head = static_cast<unsigned>(row_head % heads);
        const unsigned visible = Shuffled && row_positions
            ? static_cast<unsigned>(row_positions[row]) + 1U : static_cast<unsigned>(start) + row + 1U;
        const auto* const q_row = q + row_head * width;
        const auto* const k_head = k + (head / group) * width;
        const auto* const v_head = v + (head / group) * width;
        float sum_value = 0.0F;
        float maximum = -CUDART_INF_F;
        float denominator = 0.0F;
        if constexpr (!SingleChannel) {
            for (unsigned d = tid; d < static_cast<unsigned>(width); d += blockDim.x) {
                wide_accumulator[d] = 0.0F;
            }
        }

        for (unsigned first = 0; first < visible; first += kAttentionTile) {
            const unsigned active = min(kAttentionTile, visible - first);
            // One warp handles one dot at a time. Lanes access adjacent
            // channels of the same head, for a coalesced cache read.
            for (unsigned j = warp; j < active; j += kAttnThreads / kWarp) {
                const unsigned logical = first + j;
                const unsigned physical = Shuffled && logical < prefill_rows
                    ? static_cast<unsigned>(logical_to_physical[logical]) : logical;
                const auto* const k_row = k_head + static_cast<std::size_t>(physical) * kv_stride;
                float dot = 0.0F;
                for (unsigned d = lane; d < static_cast<unsigned>(width); d += kWarp) {
                    dot = fmaf(q_row[d], k_row[d], dot);
                }
                const float score = warp_sum(dot) * scale;
                if (!lane) {
                    // -Inf must not be mistaken for a masked entry.
                    weight[j] = isfinite(score) ? score : CUDART_NAN_F;
                    if constexpr (Shuffled) cache_row[j] = physical;
                }
            }
            __syncthreads();

            if (warp == 0) {
                const float score = lane < active ? weight[lane] : -CUDART_INF_F;
                const float next_max = fmaxf(maximum, warp_max(score));
                const float prob = lane < active ? expf(score - next_max) : 0.0F;
                const float change = expf(maximum - next_max);
                denominator = fmaf(denominator, change, warp_sum(prob));
                maximum = next_max;
                weight[lane] = prob;
                if (!lane) {
                    previous_multiplier = change;
                    normalizer = denominator;
                }
            }
            __syncthreads();

            for (unsigned d = tid; d < static_cast<unsigned>(width); d += blockDim.x) {
                float acc;
                if constexpr (SingleChannel) {
                    acc = sum_value;
                } else {
                    acc = wide_accumulator[d];
                }
                acc *= previous_multiplier;
                for (unsigned j = 0; j < active; ++j) {
                    const auto physical = Shuffled ? cache_row[j] : first + j;
                    const auto src = static_cast<std::size_t>(physical) * kv_stride + d;
                    acc = fmaf(weight[j], v_head[src], acc);
                }
                if constexpr (SingleChannel) {
                    sum_value = acc;
                } else {
                    wide_accumulator[d] = acc;
                }
            }
            __syncthreads();
        }

        // All threads have finished updating the last tile. The final barrier
        // also protects shared storage when the grid-stride loop uses it again.
        const float sum_weight = normalizer;
        auto* const out_row = out + row_head * width;
        for (unsigned d = tid; d < static_cast<unsigned>(width); d += blockDim.x) {
            if constexpr (SingleChannel) {
                out_row[d] = sum_value / sum_weight;
            } else {
                out_row[d] = wide_accumulator[d] / sum_weight;
            }
        }
        __syncthreads();
    }
}

template <class Weight>
__global__ void gather_embeddings(const std::int64_t* ids, const Weight* weight,
                                  float* out, std::size_t count, unsigned width) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const auto row = static_cast<std::size_t>(ids[i / width]);
        out[i] = as_float(weight[row * width + i % width]);
    }
}

__global__ void add_residual(float* state, const float* update, std::size_t count) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        state[i] += update[i];
    }
}

__global__ void gated_activation(float* gate, const float* up, std::size_t count) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const float g = gate[i];
        if (g < -80.0F && isfinite(g)) {
            // Rare extreme FP32 gates: preserve a small sigmoid before the
            // multiplication with a potentially large up projection.
            const double e = exp(static_cast<double>(g));
            gate[i] = static_cast<float>(static_cast<double>(g) * (e / (1.0 + e)) * up[i]);
        } else {
            const float e = expf(-fabsf(g));
            gate[i] = g * ((g < 0.0F ? e : 1.0F) / (1.0F + e)) * up[i];
        }
    }
}

template <class Weight>
__global__ void rmsnorm_rows(const float* x, const Weight* weight, float* out,
                             int rows, unsigned width, float sqrt_eps) {
    __shared__ float scratch[kThreads / kWarp + 1];
    const unsigned tid = threadIdx.x;
    for (std::size_t row = blockIdx.x; row < static_cast<std::size_t>(rows); row += gridDim.x) {
        const auto offset = row * width;
        float max_abs = 0.0F;
        for (unsigned d = tid; d < width; d += blockDim.x) {
            max_abs = fmaxf(max_abs, fabsf(x[offset + d]));
        }
        // Scaling before sum of squares avoids FP32 overflow for large
        // finite inputs, and handles all-zero rows with nonzero epsilon.
        const float scale = fmaxf(block_reduce(max_abs, scratch, true), sqrt_eps);
        float sum = 0.0F;
        for (unsigned d = tid; d < width; d += blockDim.x) {
            const float p = x[offset + d] / scale;
            sum = fmaf(p, p, sum);
        }
        const float eps_scaled = sqrt_eps / scale;
        const float inverse_rms = rsqrtf(block_reduce(sum, scratch, false) / static_cast<float>(width) +
                                        eps_scaled * eps_scaled);
        for (unsigned d = tid; d < width; d += blockDim.x) {
            out[offset + d] = (x[offset + d] / scale) * inverse_rms * as_float(weight[d]);
        }
    }
}

__global__ void narrow_to_half(const float* x, __half* out, std::size_t count) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        // Preserve the strict finite FP16 contract of CudaLinear. Failure
        // propagates through the graph and is reported at its output boundary.
        const float value = x[i];
        out[i] = __float2half_rn(fabsf(value) <= 65504.0F ? value : CUDART_NAN_F);
    }
}

template <class Weight>
__global__ void add_bias(float* x, const Weight* values, std::size_t count, unsigned width) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        x[i] += as_float(values[i % width]);
    }
}

template <bool Mapped>
__device__ void choose(float value, int index, int physical, float& best_value, int& best_index,
                       int& best_physical) {
    if (value > best_value || (value == best_value && index < best_index)) {
        best_value = value;
        best_index = index;
        if constexpr (Mapped) best_physical = physical;
    }
}

template <bool Mapped>
__device__ void warp_choose(float& value, int& index, int& physical, int& bad) {
    for (unsigned step = kWarp / 2; step; step /= 2) {
        const float other_value = __shfl_xor_sync(kMask, value, step);
        const auto other_index = __shfl_xor_sync(kMask, index, step);
        const auto other_physical = Mapped ? __shfl_xor_sync(kMask, physical, step) : 0;
        bad |= __shfl_xor_sync(kMask, bad, step);
        choose<Mapped>(other_value, other_index, other_physical, value, index, physical);
    }
}

template <bool Mapped>
__global__ void select_token(const float* logits, int vocab, std::int64_t* result,
                             const int* physical_to_logical, std::int64_t* physical_result) {
    __shared__ float warp_value[kThreads / kWarp];
    __shared__ int warp_index[kThreads / kWarp];
    __shared__ int warp_physical[kThreads / kWarp];
    __shared__ int warp_bad[kThreads / kWarp];
    const unsigned warp = threadIdx.x / kWarp;
    const unsigned lane = threadIdx.x % kWarp;
    float best_value = -CUDART_INF_F;
    int best_index = vocab;
    int best_physical = vocab;
    int bad = 0;
    for (std::size_t i = threadIdx.x; i < static_cast<std::size_t>(vocab); i += blockDim.x) {
        const float candidate = logits[i];
        if (isfinite(candidate)) {
            const auto physical = static_cast<int>(i);
            const auto logical = Mapped ? physical_to_logical[i] : physical;
            choose<Mapped>(candidate, logical, physical, best_value, best_index, best_physical);
        } else {
            bad = 1;
        }
    }
    warp_choose<Mapped>(best_value, best_index, best_physical, bad);
    if (!lane) {
        warp_value[warp] = best_value;
        warp_index[warp] = best_index;
        if constexpr (Mapped) warp_physical[warp] = best_physical;
        warp_bad[warp] = bad;
    }
    __syncthreads();
    if (warp == 0) {
        best_value = lane < kThreads / kWarp ? warp_value[lane] : -CUDART_INF_F;
        best_index = lane < kThreads / kWarp ? warp_index[lane] : vocab;
        if constexpr (Mapped) best_physical = lane < kThreads / kWarp ? warp_physical[lane] : vocab;
        bad = lane < kThreads / kWarp ? warp_bad[lane] : 0;
        warp_choose<Mapped>(best_value, best_index, best_physical, bad);
        if (!lane) {
            *result = bad ? -1 : best_index;
            if constexpr (Mapped) *physical_result = bad ? -1 : best_physical;
        }
    }
}

}  // namespace

void rope(float* q, float* k, int rows, int heads, int kv_heads, int head_dim,
          int start, const float* inverse_freq, cudaStream_t stream, const int* row_positions) {
    if (!rows) return;
    const auto count = static_cast<std::size_t>(rows) * (heads + kv_heads) * (head_dim / 2);
    const auto blocks = grid_for(count, kThreads);
    if (row_positions) {
        rotary<true><<<blocks, kThreads, 0, stream>>>(
            q, k, rows, heads, kv_heads, head_dim, start, inverse_freq, row_positions);
    } else {
        rotary<false><<<blocks, kThreads, 0, stream>>>(
            q, k, rows, heads, kv_heads, head_dim, start, inverse_freq, nullptr);
    }
    check(cudaGetLastError(), "launch CUDA Qwen2 RoPE");
}

template <bool Shuffled>
void launch_grouped_attention(const float* q, const float* key_cache, const float* value_cache,
                              float* out, int rows, int heads, int kv_heads, int head_dim,
                              int start, cudaStream_t stream, const int* row_positions,
                              const int* logical_to_physical, int prefill_rows) {
    const auto blocks = grid_for(static_cast<std::size_t>(rows) * heads, 1);
    if (head_dim <= static_cast<int>(kAttnThreads)) {
        grouped_attention<true, Shuffled><<<blocks, kAttnThreads, 0, stream>>>(
            q, key_cache, value_cache, out, rows, heads, kv_heads, head_dim, start,
            row_positions, logical_to_physical, static_cast<unsigned>(prefill_rows));
    } else {
        const auto shared_bytes = static_cast<std::size_t>(head_dim) * sizeof(float);
        grouped_attention<false, Shuffled><<<blocks, kAttnThreads, shared_bytes, stream>>>(
            q, key_cache, value_cache, out, rows, heads, kv_heads, head_dim, start,
            row_positions, logical_to_physical, static_cast<unsigned>(prefill_rows));
    }
    check(cudaGetLastError(), "launch CUDA Qwen2 grouped causal attention");
}

void attention(const float* q, const float* k, const float* v, float* key_cache,
               float* value_cache, float* out, int rows, int heads, int kv_heads,
               int head_dim, int start, cudaStream_t stream, const int* row_positions,
               const int* logical_to_physical, int prefill_rows) {
    if (!rows) return;
    const auto stride = static_cast<std::size_t>(kv_heads) * head_dim;
    const auto count = static_cast<std::size_t>(rows) * stride;
    // Prompt K/V stays in physical prefill order. Decoded rows are appended
    // normally, after the prompt region. Read keys in logical causal order.
    append_kv<<<grid_for(count, kThreads), kThreads, 0, stream>>>(
        key_cache, value_cache, k, v, count, static_cast<std::size_t>(start) * stride);
    check(cudaGetLastError(), "launch CUDA Qwen2 KV-cache append");
    if (logical_to_physical) {
        launch_grouped_attention<true>(q, key_cache, value_cache, out, rows, heads, kv_heads,
                                      head_dim, start, stream, row_positions, logical_to_physical, prefill_rows);
    } else {
        launch_grouped_attention<false>(q, key_cache, value_cache, out, rows, heads, kv_heads,
                                       head_dim, start, stream, nullptr, nullptr, 0);
    }
}

void embedding(const std::int64_t* ids, const void* weight, bool fp16,
               float* out, int rows, int width, cudaStream_t stream) {
    if (!rows) return;
    const auto n = static_cast<std::size_t>(rows) * width;
    const auto blocks = grid_for(n, kThreads);
    if (fp16) {
        gather_embeddings<<<blocks, kThreads, 0, stream>>>(
            ids, static_cast<const __half*>(weight), out, n, width);
    } else {
        gather_embeddings<<<blocks, kThreads, 0, stream>>>(
            ids, static_cast<const float*>(weight), out, n, width);
    }
    check(cudaGetLastError(), "launch CUDA Qwen2 embeddings");
}

void residual(float* state, const float* update, std::size_t count, cudaStream_t stream) {
    if (!count) return;
    add_residual<<<grid_for(count, kThreads), kThreads, 0, stream>>>(state, update, count);
    check(cudaGetLastError(), "launch CUDA Qwen2 residual addition");
}

void swiglu(float* gate, const float* up, std::size_t count, cudaStream_t stream) {
    if (!count) return;
    gated_activation<<<grid_for(count, kThreads), kThreads, 0, stream>>>(gate, up, count);
    check(cudaGetLastError(), "launch CUDA Qwen2 SwiGLU");
}

void rmsnorm(const float* x, const void* weight, bool fp16, float* out,
             int rows, int width, float eps, cudaStream_t stream) {
    if (!rows) return;
    const auto blocks = grid_for(static_cast<std::size_t>(rows), 1);
    const auto sqrt_eps = std::sqrt(eps);
    if (fp16) {
        rmsnorm_rows<<<blocks, kThreads, 0, stream>>>(
            x, static_cast<const __half*>(weight), out, rows, width, sqrt_eps);
    } else {
        rmsnorm_rows<<<blocks, kThreads, 0, stream>>>(
            x, static_cast<const float*>(weight), out, rows, width, sqrt_eps);
    }
    check(cudaGetLastError(), "launch CUDA Qwen2 RMSNorm");
}

void narrow(const float* x, void* out, std::size_t count, cudaStream_t stream) {
    if (!count) return;
    narrow_to_half<<<grid_for(count, kThreads), kThreads, 0, stream>>>(
        x, static_cast<__half*>(out), count);
    check(cudaGetLastError(), "launch CUDA Qwen2 FP16 activation conversion");
}

void bias(float* x, const void* values, bool fp16, std::size_t count, int width,
          cudaStream_t stream) {
    if (!count) return;
    const auto blocks = grid_for(count, kThreads);
    if (fp16) {
        add_bias<<<blocks, kThreads, 0, stream>>>(x, static_cast<const __half*>(values), count, width);
    } else {
        add_bias<<<blocks, kThreads, 0, stream>>>(x, static_cast<const float*>(values), count, width);
    }
    check(cudaGetLastError(), "launch CUDA Qwen2 projection bias");
}

void argmax(const float* logits, int vocab, std::int64_t* result, cudaStream_t stream) {
    select_token<false><<<1, kThreads, 0, stream>>>(logits, vocab, result, nullptr, nullptr);
    check(cudaGetLastError(), "launch CUDA Qwen2 greedy token selection");
}

void mapped_argmax(const float* logits, int vocab, const int* physical_to_logical,
                   std::int64_t* logical_result, std::int64_t* physical_result, cudaStream_t stream) {
    select_token<true><<<1, kThreads, 0, stream>>>(
        logits, vocab, logical_result, physical_to_logical, physical_result);
    check(cudaGetLastError(), "launch CUDA Qwen2 greedy token selection");
}

}  // namespace shieldtorch::cuda_qwen2
