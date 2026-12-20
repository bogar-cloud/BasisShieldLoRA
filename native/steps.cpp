#include <pybind11/pybind11.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace shieldtorch {
namespace {

struct TokenStepContext {
    std::uint64_t step = 0;
};

constexpr auto max_step = std::numeric_limits<std::uint64_t>::max();

std::uint64_t nonnegative_uint64(py::handle value, const char* name) {
    if (!PyLong_CheckExact(value.ptr())) {
        throw py::type_error(std::string(name) + " must be a non-negative int");
    }
    const auto parsed = PyLong_AsUnsignedLongLong(value.ptr());
    if (PyErr_Occurred()) {
        if (!PyErr_ExceptionMatches(PyExc_OverflowError)) {
            throw py::error_already_set();
        }
        // Distinguish an invalid negative count from a positive value outside
        // the native range, without inspecting CPython's private int layout.
        PyErr_Clear();
        const int negative = PyObject_RichCompareBool(value.ptr(), py::int_(0).ptr(), Py_LT);
        if (negative < 0) {
            throw py::error_already_set();
        }
        if (negative) {
            throw py::value_error(std::string(name) + " must be a non-negative int");
        }
        throw std::overflow_error(std::string(name) + " exceeds the native uint64 range");
    }
    if (parsed > max_step) {
        throw std::overflow_error(std::string(name) + " exceeds the native uint64 range");
    }
    return static_cast<std::uint64_t>(parsed);
}

py::object advance(const TokenStepContext& current, py::handle count) {
    const auto offset = nonnegative_uint64(count, "count");
    if (offset > max_step - current.step) {
        throw std::overflow_error("advancing the token step would exceed the native uint64 range");
    }
    // The bound method keeps the Python owner alive for this call. For a
    // no-op, pybind11 resolves the existing registered instance.
    if (offset == 0) {
        return py::cast(&current, py::return_value_policy::reference);
    }
    return py::cast(TokenStepContext{current.step + offset});
}

py::object reset(const TokenStepContext& current) {
    if (current.step == 0) {
        return py::cast(&current, py::return_value_policy::reference);
    }
    return py::cast(TokenStepContext{});
}

}  // namespace

void bind_steps(py::module_& module) {
    py::class_<TokenStepContext>(module, "TokenStepContext",
                                "Immutable host-side generation counter with a uint64 step.")
        .def(py::init([](py::handle step) { return TokenStepContext{nonnegative_uint64(step, "step")}; }),
             py::arg("step") = py::int_(0))
        .def_property_readonly("step", [](const TokenStepContext& current) { return current.step; })
        .def("advance", &advance, py::arg("count") = py::int_(1),
             "Return a new value after emitting count tokens; never synchronizes a device.")
        .def("reset", &reset, "Return the zero step without changing the current context.")
        .def("__eq__", [](const TokenStepContext& a, const TokenStepContext& b) { return a.step == b.step; },
             py::is_operator())
        .def("__hash__", [](const TokenStepContext& current) { return py::hash(py::int_(current.step)); })
        .def("__repr__", [](const TokenStepContext& current) {
            return "TokenStepContext(step=" + std::to_string(current.step) + ")";
        });
}

}  // namespace shieldtorch
