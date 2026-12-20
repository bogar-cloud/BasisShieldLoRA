#include <pybind11/pybind11.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace shieldtorch {
namespace {

struct TokenStepContext {
    std::uint64_t step = 0;
    std::array<char, 32> nonce{};
};

TokenStepContext new_session(std::uint64_t step = 0) {
    // CPython's secrets delegates to the OS CSPRNG. This runs only at
    // session construction, not on token advancement.
    const auto entropy = py::module_::import("secrets").attr("token_bytes")(32).cast<py::bytes>();
    char* bytes = nullptr;
    Py_ssize_t size = 0;
    if (PyBytes_AsStringAndSize(entropy.ptr(), &bytes, &size) != 0) {
        throw py::error_already_set();
    }
    TokenStepContext value{step};
    if (size != static_cast<Py_ssize_t>(value.nonce.size())) {
        throw std::runtime_error("session nonce source returned the wrong number of bytes");
    }
    std::memcpy(value.nonce.data(), bytes, value.nonce.size());
    return value;
}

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
    return py::cast(TokenStepContext{current.step + offset, current.nonce});
}

py::object reset(const TokenStepContext& current) {
    if (current.step == 0) {
        return py::cast(&current, py::return_value_policy::reference);
    }
    return py::cast(TokenStepContext{0, current.nonce});
}

}  // namespace

void bind_steps(py::module_& module) {
    py::class_<TokenStepContext>(module, "TokenStepContext",
                                "Immutable host-side generation counter with a uint64 step.")
        .def(py::init([](py::handle step) { return new_session(nonnegative_uint64(step, "step")); }),
             py::arg("step") = py::int_(0))
        .def_property_readonly("step", [](const TokenStepContext& current) { return current.step; })
        .def_property_readonly("nonce", [](const TokenStepContext& current) {
            return py::bytes(current.nonce.data(), current.nonce.size());
        })
        .def_static("new_session", [] { return new_session(); },
                    "Start a new session with an OS-generated nonce.")
        .def("advance", &advance, py::arg("count") = py::int_(1),
             "Return a new value after emitting count tokens; never synchronizes a device.")
        .def("reset", &reset, "Rewind this session without minting a new nonce.")
        .def("__eq__", [](const TokenStepContext& a, const TokenStepContext& b) { return a.step == b.step; },
             py::is_operator())
        .def("__hash__", [](const TokenStepContext& current) { return py::hash(py::int_(current.step)); })
        .def("__repr__", [](const TokenStepContext& current) {
            return "TokenStepContext(step=" + std::to_string(current.step) + ")";
        });
}

}  // namespace shieldtorch
