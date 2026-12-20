#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace shieldtorch {
void bind_verify(py::module_&);
void bind_steps(py::module_&);
void bind_roles(py::module_&);
void bind_operators(py::module_&);
void bind_arena(py::module_&);
void bind_basis(py::module_&);
void bind_qwen_rope(py::module_&);
void bind_qwen_cache(py::module_&);
void bind_qwen_attention(py::module_&);
void bind_qwen_swiglu(py::module_&);
void bind_qwen_decode(py::module_&);
void bind_cuda(py::module_&);
void bind_cuda_qwen2(py::module_&);
}  // namespace shieldtorch

PYBIND11_MODULE(_core, module) {
    module.doc() = "ShieldTorch native operations and runtime primitives, with optional CUDA.";
#ifdef SHIELDTORCH_SANITIZED
    module.attr("build_profile") = "asan-ubsan";
#else
    module.attr("build_profile") = "release";
#endif
#ifdef SHIELDTORCH_BIND_VERIFY
    shieldtorch::bind_verify(module);
#endif
#ifdef SHIELDTORCH_BIND_STEPS
    shieldtorch::bind_steps(module);
#endif
#ifdef SHIELDTORCH_BIND_ROLES
    shieldtorch::bind_roles(module);
#endif
#ifdef SHIELDTORCH_BIND_OPERATORS
    shieldtorch::bind_operators(module);
#endif
#ifdef SHIELDTORCH_BIND_ARENA
    shieldtorch::bind_arena(module);
#endif
#ifdef SHIELDTORCH_BIND_BASIS
    shieldtorch::bind_basis(module);
#endif
#ifdef SHIELDTORCH_BIND_QWEN_ROPE
    shieldtorch::bind_qwen_rope(module);
#endif
#ifdef SHIELDTORCH_BIND_QWEN_CACHE
    shieldtorch::bind_qwen_cache(module);
#endif
#ifdef SHIELDTORCH_BIND_QWEN_ATTENTION
    shieldtorch::bind_qwen_attention(module);
#endif
#ifdef SHIELDTORCH_BIND_QWEN_SWIGLU
    shieldtorch::bind_qwen_swiglu(module);
#endif
#ifdef SHIELDTORCH_BIND_QWEN_DECODE
    shieldtorch::bind_qwen_decode(module);
#endif
#ifdef SHIELDTORCH_BIND_CUDA
    module.attr("cuda_compiled") = true;
    shieldtorch::bind_cuda(module);
    shieldtorch::bind_cuda_qwen2(module);
#else
    module.attr("cuda_compiled") = false;
    module.def("cuda_available", [](int) { return false; }, py::arg("device") = 0);
#endif
}
