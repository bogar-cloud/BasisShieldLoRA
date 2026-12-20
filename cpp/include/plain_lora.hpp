#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace plain_lora {

// Non-owning row-major views of caller-supplied FP32 weights.
struct Weights {
    std::size_t in_features{};
    std::size_t out_features{};
    std::size_t rank{};
    float alpha{};
    std::span<const float> base_weight{};  // [out_features, in_features]
    std::span<const float> a{};            // [in_features, rank]
    std::span<const float> b{};            // [rank, out_features]
    std::span<const float> bias{};       // empty or [out_features]
};

// x is [rows, in_features]; the returned buffer is [rows, out_features].
// The caller may flatten any leading batch dimensions into rows.
// Throws std::invalid_argument for invalid arguments and std::length_error
// for overflowing shape products.
[[nodiscard]] std::vector<float> forward(
    std::span<const float> x,
    std::size_t rows,
    const Weights& weights);

}  // namespace plain_lora
