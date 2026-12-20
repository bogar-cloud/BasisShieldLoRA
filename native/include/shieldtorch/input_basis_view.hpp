#pragma once

#include <pybind11/pytypes.h>

#include <cstddef>
#include <span>

namespace shieldtorch {

struct NativeBasisRotation {
    double cosine;
    double sine;
};

struct NativeInputBasisView {
    std::span<const std::size_t> permutation;
    std::span<const NativeBasisRotation> rotations;
};

// Internal CUDA upload path. The Python owner must live until the upload
// completes. This does not expose the derived coordinates through pybind.
NativeInputBasisView input_basis_view(pybind11::handle basis);

} // namespace shieldtorch
