#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace py = pybind11;

namespace shieldtorch {
namespace {

const float* checked_data(const py::array& array, const char* name) {
    if (!array.dtype().is(py::dtype::of<float>())) {
        throw py::type_error(std::string(name) + " must have native-endian float32 dtype");
    }
    if ((array.flags() & py::array::c_style) == 0) {
        throw py::value_error(std::string(name) + " must be C-contiguous");
    }
    const void* const data = array.data();
    if (reinterpret_cast<std::uintptr_t>(data) % alignof(float) != 0) {
        throw py::value_error(std::string(name) + " must be aligned for float32");
    }
    return static_cast<const float*>(data);
}

float swiglu_element(float gate, float up) {
    // Both branches exponentiate a nonpositive argument. Using a wide
    // intermediate also avoids rounding a small sigmoid to zero before it
    // is multiplied by a large (but finite) up projection.
    const double g = static_cast<double>(gate);
    const double e = std::exp(-std::abs(g));
    const double sigmoid = (g < 0.0 ? e : 1.0) / (1.0 + e);
    const double y = g * sigmoid * static_cast<double>(up);
    constexpr double max_f32 = static_cast<double>(std::numeric_limits<float>::max());
    if (y > max_f32) {
        return std::numeric_limits<float>::infinity();
    }
    if (y < -max_f32) {
        return -std::numeric_limits<float>::infinity();
    }
    return static_cast<float>(y);
}

py::array_t<float> qwen2_swiglu(const py::array& gate, const py::array& up) {
    if (gate.ndim() < 1 || gate.ndim() != up.ndim() || gate.size() <= 0 || up.size() <= 0) {
        throw py::value_error("gate and up must have the same nonempty shape [..., intermediate]");
    }
    for (py::ssize_t axis = 0; axis < gate.ndim(); ++axis) {
        if (gate.shape(axis) != up.shape(axis)) {
            throw py::value_error("gate and up must have the same nonempty shape [..., intermediate]");
        }
    }

    const auto* gate_data = checked_data(gate, "gate");
    const auto* up_data = checked_data(up, "up");
    const auto count = static_cast<std::size_t>(gate.size());
    const std::vector<py::ssize_t> shape(gate.shape(), gate.shape() + gate.ndim());
    py::array_t<float> result(shape);
    auto* out = result.mutable_data();
    {
        // The input owners stay alive while computing. Callers must not
        // mutate the source arrays concurrently with the operation.
        py::gil_scoped_release release;
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = swiglu_element(gate_data[i], up_data[i]);
        }
    }
    return result;
}

}  // namespace

void bind_qwen_swiglu(py::module_& module) {
    module.def("qwen2_swiglu", &qwen2_swiglu, py::arg("gate").noconvert(), py::arg("up").noconvert(),
               "Compute SiLU(gate) * up for matching nonempty contiguous CPU float32 arrays.");
}

}  // namespace shieldtorch
