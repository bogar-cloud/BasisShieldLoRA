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

// Keep the native entry points deliberately strict. In particular, accepting an
// object through NumPy's conversion protocol could load or copy a Torch tensor.
const float* float32_data(const py::array& array, const char* name) {
    if (!array.dtype().is(py::dtype::of<float>())) {
        throw py::type_error(std::string(name) + " must have native-endian float32 dtype");
    }
    if ((array.flags() & py::array::c_style) == 0) {
        throw py::value_error(std::string(name) + " must be C-contiguous");
    }
    const auto* data = array.data();
    if (array.size() != 0 && reinterpret_cast<std::uintptr_t>(data) % alignof(float) != 0) {
        throw py::value_error(std::string(name) + " must be aligned for float32");
    }
    return static_cast<const float*>(data);
}

std::size_t row_count(const py::array& x, py::ssize_t feature_count) {
    // NumPy has already checked the total dimensions of an existing array;
    // calculating rows from size also handles zero-size leading axes.
    return static_cast<std::size_t>(x.size() / feature_count);
}

std::vector<py::ssize_t> output_shape(const py::array& x, py::ssize_t out_width) {
    std::vector<py::ssize_t> shape(x.shape(), x.shape() + x.ndim());
    shape.back() = out_width;
    return shape;
}

void check_allocation(std::size_t rows, py::ssize_t out_width) {
    const auto max_elements =
        static_cast<std::size_t>(std::numeric_limits<py::ssize_t>::max()) / sizeof(float);
    if (rows > max_elements / static_cast<std::size_t>(out_width)) {
        throw py::value_error("output exceeds the supported allocation size");
    }
}

py::array_t<float> fused_shield_linear(const py::array& x, const py::array& weight,
                                     const py::object& bias) {
    if (x.ndim() < 1 || weight.ndim() != 2) {
        throw py::value_error("x must have at least one axis and weight must have shape [out, in]");
    }
    const auto in = weight.shape(1);
    const auto out = weight.shape(0);
    if (in <= 0 || out <= 0 || x.shape(x.ndim() - 1) != in) {
        throw py::value_error("in and out widths must be positive and the final x axis must match in");
    }
    const auto* x_ptr = float32_data(x, "x");
    const auto* w_ptr = float32_data(weight, "weight");
    const float* b_ptr = nullptr;
    if (!bias.is_none()) {
        if (!py::isinstance<py::array>(bias)) {
            throw py::type_error("bias must be a NumPy ndarray or None");
        }
        // The bias argument retains ownership throughout the call.
        const auto array = py::reinterpret_borrow<py::array>(bias);
        if (array.ndim() != 1 || array.shape(0) != out) {
            throw py::value_error("bias must have shape [out]");
        }
        b_ptr = float32_data(array, "bias");
    }
    const auto rows = row_count(x, in);
    check_allocation(rows, out);
    py::array_t<float> result(output_shape(x, out));
    auto* out_ptr = result.mutable_data();
    const auto in_size = static_cast<std::size_t>(in);
    const auto out_size = static_cast<std::size_t>(out);
    {
        // The caller must not mutate input arrays during an operation. Their
        // references and the new result remain alive while the GIL is released.
        py::gil_scoped_release release;
        for (std::size_t row = 0; row < rows; ++row) {
            const auto* x_row = x_ptr + row * in_size;
            auto* result_row = out_ptr + row * out_size;
            for (std::size_t j = 0; j < out_size; ++j) {
                const auto* w_row = w_ptr + j * in_size;
                double sum = 0.0;
                for (std::size_t k = 0; k < in_size; ++k) {
                    sum += static_cast<double>(x_row[k]) * static_cast<double>(w_row[k]);
                }
                if (b_ptr != nullptr) {
                    sum += static_cast<double>(b_ptr[j]);
                }
                result_row[j] = static_cast<float>(sum);
            }
        }
    }
    return result;
}

py::array_t<float> fused_shield_rmsnorm(const py::array& x, const py::array& weight, double eps) {
    if (!std::isfinite(eps) || eps <= 0.0) {
        throw py::value_error("eps must be finite and positive");
    }
    if (x.ndim() < 1 || weight.ndim() != 1) {
        throw py::value_error("x must have at least one axis and weight must have shape [hidden]");
    }
    const auto hidden = weight.shape(0);
    if (hidden <= 0 || x.shape(x.ndim() - 1) != hidden) {
        throw py::value_error("hidden width must be positive and match the final x axis");
    }
    const auto* x_ptr = float32_data(x, "x");
    const auto* w_ptr = float32_data(weight, "weight");
    const auto rows = row_count(x, hidden);
    check_allocation(rows, hidden);
    py::array_t<float> result(output_shape(x, hidden));
    auto* out_ptr = result.mutable_data();
    const auto width = static_cast<std::size_t>(hidden);
    {
        py::gil_scoped_release release;
        for (std::size_t row = 0; row < rows; ++row) {
            const auto* x_row = x_ptr + row * width;
            auto* result_row = out_ptr + row * width;
            double sum_sq = 0.0;
            for (std::size_t j = 0; j < width; ++j) {
                const auto value = static_cast<double>(x_row[j]);
                sum_sq += value * value;
            }
            const double scale = 1.0 / std::sqrt(sum_sq / static_cast<double>(width) + eps);
            for (std::size_t j = 0; j < width; ++j) {
                result_row[j] = static_cast<float>(static_cast<double>(x_row[j]) * scale *
                                                   static_cast<double>(w_ptr[j]));
            }
        }
    }
    return result;
}

} // namespace

void bind_operators(py::module_& module) {
    module.def("fused_shield_linear", &fused_shield_linear, py::arg("x").noconvert(),
               py::arg("weight").noconvert(), py::arg("bias") = py::none(),
               "Compute x @ weight.T + bias using contiguous CPU float32 NumPy arrays.");
    module.def("fused_shield_rmsnorm", &fused_shield_rmsnorm, py::arg("x").noconvert(),
               py::arg("weight").noconvert(), py::arg("eps") = 1e-5,
               "Normalize the final axis of a contiguous CPU float32 NumPy array.");
}

} // namespace shieldtorch
