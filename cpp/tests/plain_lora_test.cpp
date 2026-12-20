#include "plain_lora.hpp"

#include <array>
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

constexpr std::array x{2.0F, 0.0F, -1.0F, -1.0F, 3.0F, 1.0F};
constexpr std::array base{
    1.0F, 2.0F, -1.0F, 0.5F, -1.0F, 3.0F, -1.0F, 4.0F, 0.0F, 0.0F, 1.0F, 1.0F,
};
constexpr std::array a{1.0F, 2.0F, -1.0F, 0.0F, 0.0F, 1.0F};
constexpr std::array b{2.0F, -1.0F, 0.0F, 2.0F, 1.0F, 3.0F, -2.0F, 0.5F};
constexpr std::array bias{1.0F, -2.0F, 0.5F, -1.0F};
constexpr plain_lora::Weights valid{3, 4, 2, 3.0F, base, a, b, bias};

void require(bool condition, const char* label) {
    if (!condition) {
        throw std::runtime_error(label);
    }
}

void require_near(std::span<const float> actual, std::span<const float> expected) {
    require(actual.size() == expected.size(), "wrong output size");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (!(std::abs(actual[i] - expected[i]) <= 1e-6F)) {
            throw std::runtime_error(
                "output[" + std::to_string(i) + "]: expected " + std::to_string(expected[i]) +
                ", got " + std::to_string(actual[i]));
        }
    }
}

template <typename Expected, typename Function>
void require_throws(Function function, const char* label) {
    try {
        function();
    } catch (const Expected&) {
        return;
    }
    throw std::runtime_error(label);
}

void test_batch_with_bias() {
    // Independent hand calculations from x W^T + bias + (alpha / rank) x A B.
    constexpr std::array expected{14.5F, 6.5F, -10.5F, 6.25F, -8.5F, -1.0F, 16.5F, -9.75F};
    require_near(plain_lora::forward(x, 2, valid), expected);
}

void test_without_bias() {
    auto weights = valid;
    weights.bias = {};
    constexpr std::array expected{13.5F, 8.5F, -11.0F, 7.25F, -9.5F, 1.0F, 16.0F, -8.75F};
    require_near(plain_lora::forward(x, 2, weights), expected);
}

void test_zero_adapter() {
    constexpr std::array<float, b.size()> zero_b{};
    constexpr std::array expected{4.0F, -4.0F, -1.5F, -2.0F, 5.0F, -2.5F, 13.5F, 3.0F};
    auto weights = valid;
    weights.b = zero_b;
    require_near(plain_lora::forward(x, 2, weights), expected);
    weights = valid;
    weights.alpha = 0.0F;
    require_near(plain_lora::forward(x, 2, weights), expected);
}

void test_empty_batch() {
    require(plain_lora::forward({}, 0, valid).empty(), "empty batch was not empty");
}

void test_rank_larger_than_layer() {
    constexpr std::array input{3.0F};
    constexpr std::array weight{2.0F};
    constexpr std::array factor_a{1.0F, 2.0F};
    constexpr std::array factor_b{2.0F, -0.5F};
    const plain_lora::Weights weights{1, 1, 2, 4.0F, weight, factor_a, factor_b};
    constexpr std::array expected{12.0F};
    require_near(plain_lora::forward(input, 1, weights), expected);
}

void test_invalid_parameters() {
    const auto verify = [](const plain_lora::Weights& weights, const char* label) {
        require_throws<std::invalid_argument>(
            [&] { (void)plain_lora::forward(x, 2, weights); }, label);
    };
    const plain_lora::Weights unspecified;
    verify(unspecified, "default weights were accepted");
    auto weights = valid;
    weights.rank = 0;
    verify(weights, "zero rank was accepted");
    weights = valid;
    weights.in_features = 0;
    verify(weights, "zero input width was accepted");
    weights = valid;
    weights.out_features = 0;
    verify(weights, "zero output width was accepted");
    weights = valid;
    weights.alpha = std::numeric_limits<float>::infinity();
    verify(weights, "non-finite alpha was accepted");
    weights = valid;
    weights.base_weight = weights.base_weight.first(weights.base_weight.size() - 1);
    verify(weights, "short base weight was accepted");
    weights = valid;
    weights.a = weights.a.first(weights.a.size() - 1);
    verify(weights, "short A was accepted");
    weights = valid;
    weights.b = weights.b.first(weights.b.size() - 1);
    verify(weights, "short B was accepted");
    weights = valid;
    weights.bias = weights.bias.first(weights.bias.size() - 1);
    verify(weights, "short bias was accepted");
    require_throws<std::invalid_argument>(
        [&] { (void)plain_lora::forward(std::span{x}.first(5), 2, valid); },
        "short input was accepted");
}

void test_overflow() {
    const auto max = std::numeric_limits<std::size_t>::max();
    require_throws<std::length_error>(
        [&] { (void)plain_lora::forward({}, max, valid); },
        "overflowing input shape was accepted");
    auto weights = valid;
    weights.rank = max;
    require_throws<std::length_error>(
        [&] { (void)plain_lora::forward(x, 2, weights); },
        "overflowing matrix shape was accepted");
}

}  // namespace

int main() {
    try {
        test_batch_with_bias();
        test_without_bias();
        test_zero_adapter();
        test_empty_batch();
        test_rank_larger_than_layer();
        test_invalid_parameters();
        test_overflow();
        std::cout << "7 test groups passed\n";
    } catch (const std::exception& error) {
        std::cerr << "PlainLoRA test failed: " << error.what() << '\n';
        return 1;
    }
}
