#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace shieldtorch {
namespace {

// Bound temporary storage and geometry while leaving room for Qwen2's
// supported contexts. The actual context limit belongs to the model.
constexpr py::ssize_t kMaxTokens = 1 << 20;
constexpr py::ssize_t kMaxHeads = 1 << 12;
constexpr py::ssize_t kMaxHeadDim = 1 << 12;

const float* float32_data(const py::array& x, const char* name) {
    if (!x.dtype().is(py::dtype::of<float>())) {
        throw py::type_error(std::string(name) + " must have native-endian float32 dtype");
    }
    if ((x.flags() & py::array::c_style) == 0) {
        throw py::value_error(std::string(name) + " must be C-contiguous");
    }
    const void* const pointer = x.data();
    if (x.size() != 0 && reinterpret_cast<std::uintptr_t>(pointer) % alignof(float) != 0) {
        throw py::value_error(std::string(name) + " must be aligned for float32");
    }
    return static_cast<const float*>(pointer);
}

std::size_t position_start_value(py::handle value) {
    if (!PyLong_CheckExact(value.ptr())) {
        throw py::type_error("position_start must be a nonnegative int");
    }
    const auto position = PyLong_AsUnsignedLongLong(value.ptr());
    if (PyErr_Occurred()) {
        if (!PyErr_ExceptionMatches(PyExc_OverflowError)) {
            throw py::error_already_set();
        }
        PyErr_Clear();
        throw py::value_error("position_start is outside the supported position range");
    }
    if (position > static_cast<unsigned long long>(kMaxTokens)) {
        throw py::value_error("position_start is outside the supported position range");
    }
    return static_cast<std::size_t>(position);
}

double dot(const float* q, const float* k, std::size_t width) noexcept {
    // Independent accumulation lanes let an optimized build process typical
    // head widths efficiently without fast-math or a lossy FP32 sum.
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    std::size_t d = 0;
    for (; d + 4 <= width; d += 4) {
        s0 += static_cast<double>(q[d]) * static_cast<double>(k[d]);
        s1 += static_cast<double>(q[d + 1]) * static_cast<double>(k[d + 1]);
        s2 += static_cast<double>(q[d + 2]) * static_cast<double>(k[d + 2]);
        s3 += static_cast<double>(q[d + 3]) * static_cast<double>(k[d + 3]);
    }
    double sum = (s0 + s1) + (s2 + s3);
    for (; d < width; ++d) {
        sum += static_cast<double>(q[d]) * static_cast<double>(k[d]);
    }
    return sum;
}

py::array_t<float> qwen2_gqa(const py::array& q, const py::array& k, const py::array& v,
                              py::handle position_start) {
    if (q.ndim() != 3 || k.ndim() != 3 || v.ndim() != 3) {
        throw py::value_error("expected q [query_tokens, query_heads, head_dim] and k/v [kv_tokens, kv_heads, head_dim]");
    }
    const auto tq = q.shape(0);
    const auto tk = k.shape(0);
    const auto hq = q.shape(1);
    const auto hk = k.shape(1);
    const auto width = q.shape(2);
    if (tq > kMaxTokens || tk > kMaxTokens || hq <= 0 || hq > kMaxHeads ||
        hk <= 0 || hk > kMaxHeads || width <= 0 || width > kMaxHeadDim) {
        throw py::value_error("attention tensor geometry exceeds the supported range");
    }
    if (v.shape(0) != tk || v.shape(1) != hk || v.shape(2) != width || k.shape(2) != width) {
        throw py::value_error("k/v shapes must match and their head_dim must match q");
    }
    if (hq % hk != 0) {
        throw py::value_error("query_heads must be divisible by kv_heads");
    }
    const auto start = position_start_value(position_start);
    const auto q_tokens = static_cast<std::size_t>(tq);
    const auto kv_tokens = static_cast<std::size_t>(tk);
    if (start > kv_tokens || q_tokens > kv_tokens - start) {
        throw py::value_error("q positions must be covered by the k/v prefix");
    }

    const auto* const q_data = float32_data(q, "q");
    const auto* const k_data = float32_data(k, "k");
    const auto* const v_data = float32_data(v, "v");
    py::array_t<float> out({tq, hq, width});
    if (q_tokens == 0) {
        return out;
    }

    auto* const out_data = out.mutable_data();
    const auto q_heads = static_cast<std::size_t>(hq);
    const auto kv_heads = static_cast<std::size_t>(hk);
    const auto head_width = static_cast<std::size_t>(width);
    const auto q_stride = q_heads * head_width;
    const auto kv_stride = kv_heads * head_width;
    const auto group_size = q_heads / kv_heads;
    const auto scale = 1.0 / std::sqrt(static_cast<double>(head_width));
    // One score row, reused for all tokens and heads. Neither a dense causal
    // mask nor repeated K/V heads are materialized.
    std::vector<double> scores(start + q_tokens);
    std::vector<double> weighted(head_width);
    {
        // All array owners remain alive; callers must not mutate their inputs
        // concurrently. Exceptions are translated after the GIL is reacquired.
        py::gil_scoped_release release;
        for (std::size_t token = 0; token < q_tokens; ++token) {
            const auto visible = start + token + 1;
            for (std::size_t head = 0; head < q_heads; ++head) {
                const auto kv_offset = (head / group_size) * head_width;
                const auto q_offset = token * q_stride + head * head_width;
                const auto* const q_row = q_data + q_offset;
                auto maximum = -std::numeric_limits<double>::infinity();
                for (std::size_t i = 0; i < visible; ++i) {
                    const auto score = scale * dot(q_row, k_data + i * kv_stride + kv_offset, head_width);
                    if (!std::isfinite(score)) {
                        throw std::invalid_argument("attention scores must be finite");
                    }
                    scores[i] = score;
                    maximum = std::max(maximum, score);
                }

                std::fill(weighted.begin(), weighted.end(), 0.0);
                double normalizer = 0.0;
                for (std::size_t i = 0; i < visible; ++i) {
                    const auto weight = std::exp(scores[i] - maximum);
                    normalizer += weight;
                    const auto* const v_row = v_data + i * kv_stride + kv_offset;
                    for (std::size_t d = 0; d < head_width; ++d) {
                        weighted[d] += weight * static_cast<double>(v_row[d]);
                    }
                }
                auto* const out_row = out_data + q_offset;
                for (std::size_t d = 0; d < head_width; ++d) {
                    const auto value = weighted[d] / normalizer;
                    if (!std::isfinite(value)) {
                        throw std::invalid_argument("attention values must be finite");
                    }
                    out_row[d] = static_cast<float>(value);
                }
            }
        }
    }
    return out;
}

}  // namespace

void bind_qwen_attention(py::module_& module) {
    module.def("qwen2_gqa", &qwen2_gqa, py::arg("q").noconvert(), py::arg("k").noconvert(),
               py::arg("v").noconvert(), py::arg("position_start"),
               "CPU float32 grouped-query attention with a causal mask and absolute query positions. "
               "K/V cover a prefix beginning at token zero.");
}

}  // namespace shieldtorch
