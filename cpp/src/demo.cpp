#include "plain_lora.hpp"

#include <array>
#include <iostream>

int main() {
    constexpr std::array x{2.0F, -1.0F};
    constexpr std::array w{1.0F, 2.0F, -1.0F, 3.0F};
    constexpr std::array a{1.0F, 0.5F};
    constexpr std::array b{0.25F, -0.5F};
    constexpr std::array bias{0.25F, 0.5F};
    const plain_lora::Weights weights{2, 2, 1, 2.0F, w, a, b, bias};
    const auto y = plain_lora::forward(x, 1, weights);
    std::cout << '[' << y[0] << ", " << y[1] << "]\n";
}
