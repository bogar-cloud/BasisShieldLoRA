#pragma once

#include <pybind11/numpy.h>

#include <cstdint>
#include <string>

namespace shieldtorch::detail {

// Position arrays use physical-row -> logical-position indexing. Callers
// copy or invert consumed values before releasing the GIL for computation.
inline const std::int64_t* qwen_position_data(const pybind11::array& positions,
                                              pybind11::ssize_t rows, const char* name) {
    namespace py = pybind11;
    if (!positions.dtype().is(py::dtype::of<std::int64_t>())) {
        throw py::type_error(std::string(name) + " must have native-endian int64 dtype");
    }
    if (positions.ndim() != 1 || positions.shape(0) != rows) {
        throw py::value_error(std::string(name) + " must be one-dimensional with one position per row");
    }
    if ((positions.flags() & py::array::c_style) == 0) {
        throw py::value_error(std::string(name) + " must be C-contiguous");
    }
    const void* const pointer = positions.data();
    if (rows != 0 && reinterpret_cast<std::uintptr_t>(pointer) % alignof(std::int64_t) != 0) {
        throw py::value_error(std::string(name) + " must be aligned for int64");
    }
    return static_cast<const std::int64_t*>(pointer);
}

}  // namespace shieldtorch::detail
