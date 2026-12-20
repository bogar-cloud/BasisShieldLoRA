#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace shieldtorch {
void bind_verify(py::module_&);
void bind_steps(py::module_&);
void bind_roles(py::module_&);
void bind_operators(py::module_&);
void bind_arena(py::module_&);
void bind_basis(py::module_&);
}  // namespace shieldtorch

PYBIND11_MODULE(_core, module) {
    module.doc() = "ShieldTorch native CPU operations and runtime primitives.";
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
}
