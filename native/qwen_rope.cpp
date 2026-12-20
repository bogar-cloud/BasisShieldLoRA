#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace py = pybind11;

namespace shieldtorch {
namespace {

// Bound positions to the nonnegative signed-32-bit range. This is well
// beyond Qwen2's context limits, and keeps adding per-token offsets safe.
constexpr auto kMaxPosition =
    static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());

std::uint64_t parse_position_start(py::handle value) {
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
    if (position > kMaxPosition) {
        throw py::value_error("position_start is outside the supported position range");
    }
    return static_cast<std::uint64_t>(position);
}

py::array_t<float> qwen2_rope(const py::array& x, py::handle position_start, double theta) {
    if (x.ndim() != 3 || x.shape(1) <= 0 || x.shape(2) <= 0 || x.shape(2) % 2 != 0) {
        throw py::value_error("x must have shape [tokens, heads, even head_dim], with positive heads and head_dim");
    }
    if (!x.dtype().is(py::dtype::of<float>())) {
        throw py::type_error("x must have native-endian float32 dtype");
    }
    if ((x.flags() & py::array::c_style) == 0) {
        throw py::value_error("x must be C-contiguous");
    }
    const auto* raw = x.data();
    if (x.size() != 0 && reinterpret_cast<std::uintptr_t>(raw) % alignof(float) != 0) {
        throw py::value_error("x must be aligned for float32");
    }
    if (!std::isfinite(theta) || theta <= 0.0 ||
        theta > static_cast<double>(std::numeric_limits<float>::max())) {
        throw py::value_error("theta must be finite and positive in float32");
    }
    const auto base = static_cast<float>(theta);
    if (base == 0.0F) {
        throw py::value_error("theta must be finite and positive in float32");
    }
    const auto start = parse_position_start(position_start);
    const auto tokens = static_cast<std::uint64_t>(x.shape(0));
    if (tokens != 0 && tokens - 1 > kMaxPosition - start) {
        throw py::value_error("token positions exceed the supported position range");
    }

    py::array_t<float> output({x.shape(0), x.shape(1), x.shape(2)});
    if (tokens == 0) {
        return output;
    }

    const auto heads = static_cast<std::size_t>(x.shape(1));
    const auto width = static_cast<std::size_t>(x.shape(2));
    const auto half = width / 2;
    const auto last_position = static_cast<float>(start + tokens - 1);
    std::vector<float> inverse_frequency(half);
    std::vector<float> cosine(half);
    std::vector<float> sine(half);
    // As in the Qwen2 rotary coefficient path, frequencies and phase are
    // calculated in FP32, even when weights are stored as FP16 elsewhere.
    for (std::size_t j = 0; j < half; ++j) {
        const auto exponent = static_cast<float>(j) / static_cast<float>(half);
        const auto frequency = 1.0F / std::pow(base, exponent);
        if (!std::isfinite(frequency) || !std::isfinite(frequency * last_position)) {
            throw py::value_error("rotary phase exceeds the supported float32 range");
        }
        inverse_frequency[j] = frequency;
    }

    const auto* source = static_cast<const float*>(raw);
    auto* dest = output.mutable_data();
    {
        // Keep both Python owners alive for this computation. The caller
        // must not concurrently mutate the input NumPy buffer.
        py::gil_scoped_release release;
        for (std::uint64_t token = 0; token < tokens; ++token) {
            const auto position = static_cast<float>(start + token);
            for (std::size_t j = 0; j < half; ++j) {
                const auto phase = position * inverse_frequency[j];
                cosine[j] = std::cos(phase);
                sine[j] = std::sin(phase);
            }
            const auto row = static_cast<std::size_t>(token) * heads;
            for (std::size_t head = 0; head < heads; ++head) {
                const auto offset = (row + head) * width;
                for (std::size_t j = 0; j < half; ++j) {
                    // Qwen2's rotate_half pairs the first and second halves
                    // of a head; adjoining channels are not the pairs.
                    const auto a = source[offset + j];
                    const auto b = source[offset + half + j];
                    dest[offset + j] = a * cosine[j] - b * sine[j];
                    dest[offset + half + j] = b * cosine[j] + a * sine[j];
                }
            }
        }
    }
    return output;
}

}  // namespace

void bind_qwen_rope(py::module_& module) {
    module.def("qwen2_rope", &qwen2_rope, py::arg("x").noconvert(),
               py::arg("position_start"), py::arg("theta"),
               "Apply Qwen2 split-half RoPE to CPU float32 [tokens, heads, head_dim] from position_start.");
}

}  // namespace shieldtorch
