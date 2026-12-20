#include "plain_lora.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace plain_lora {
namespace {

std::size_t checked_product(std::size_t lhs, std::size_t rhs) {
    if (rhs != 0 && lhs > std::numeric_limits<std::size_t>::max() / rhs) {
        throw std::length_error("tensor shape product overflows size_t");
    }
    return lhs * rhs;
}

void check_size(std::span<const float> buffer, std::size_t size, const char* name) {
    if (buffer.size() != size) {
        throw std::invalid_argument(std::string{name} + ": buffer size does not match shape");
    }
}

}  // namespace

std::vector<float> forward(std::span<const float> x, std::size_t rows, const Weights& w) {
    const auto [in, out, rank, alpha, base, a, b, bias] = w;
    if (in == 0 || out == 0 || rank == 0) {
        throw std::invalid_argument("in_features, out_features and rank must be positive");
    }
    if (!std::isfinite(alpha)) {
        throw std::invalid_argument("alpha must be finite");
    }

    check_size(base, checked_product(out, in), "base_weight");
    check_size(a, checked_product(in, rank), "A");
    check_size(b, checked_product(rank, out), "B");
    if (!bias.empty()) {
        check_size(bias, out, "bias");
    }
    check_size(x, checked_product(rows, in), "x");
    const auto output_size = checked_product(rows, out);
    if (rows == 0) {
        return {};
    }

    const auto scaling = static_cast<float>(static_cast<double>(alpha) / static_cast<double>(rank));
    std::vector<float> output(output_size);
    std::vector<float> hidden(rank);
    for (std::size_t row = 0; row < rows; ++row) {
        const auto input = x.subspan(row * in, in);
        for (std::size_t k = 0; k < rank; ++k) {
            float sum = 0;
            for (std::size_t i = 0; i < in; ++i) {
                sum += input[i] * a[i * rank + k];
            }
            hidden[k] = sum;
        }
        for (std::size_t j = 0; j < out; ++j) {
            float base_sum = 0;
            for (std::size_t i = 0; i < in; ++i) {
                base_sum += input[i] * base[j * in + i];
            }
            if (!bias.empty()) {
                base_sum += bias[j];
            }
            float delta = 0;
            for (std::size_t k = 0; k < rank; ++k) {
                delta += hidden[k] * b[k * out + j];
            }
            output[row * out + j] = base_sum + scaling * delta;
        }
    }
    return output;
}

}  // namespace plain_lora
