#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "include/shieldtorch/generation_timing.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace shieldtorch {
namespace {

constexpr std::int64_t kMaxTokens = 1 << 20;
constexpr std::int64_t kMaxVocabulary = 1 << 24;

std::int64_t checked_int(py::handle value, const char* name, std::int64_t low, std::int64_t high) {
    if (!PyLong_CheckExact(value.ptr())) {
        throw py::type_error(std::string(name) + " must be an integer");
    }
    const auto number = value.cast<std::int64_t>();
    if (number < low || number > high) {
        throw py::value_error(std::string(name) + " is out of range");
    }
    return number;
}

template <typename Scalar>
bool aligned(const py::array& array) {
    return reinterpret_cast<std::uintptr_t>(array.data()) % alignof(Scalar) == 0;
}

template <bool Profile = false>
py::array_t<std::int64_t> greedy_decode_impl(const py::array& prompt, py::handle budget_arg,
                                             py::handle vocabulary_arg, const py::tuple& eos_ids,
                                             const py::function& forward_step, GenerationTiming* timing) {
    if constexpr (Profile) timing->start = GenerationTiming::Clock::now();
    if (prompt.ndim() != 1 || prompt.shape(0) <= 0 || prompt.shape(0) > kMaxTokens ||
        !prompt.dtype().is(py::dtype::of<std::int64_t>()) ||
        (prompt.flags() & py::array::c_style) == 0 || !aligned<std::int64_t>(prompt)) {
        throw py::value_error("prompt must be nonempty aligned, contiguous, native int64 [tokens]");
    }
    const auto budget = checked_int(budget_arg, "max_new_tokens", 0, kMaxTokens - prompt.shape(0));
    const auto vocabulary = checked_int(vocabulary_arg, "vocab_size", 1, kMaxVocabulary);
    std::vector<std::int64_t> eos;
    eos.reserve(eos_ids.size());
    for (const auto value : eos_ids) {
        eos.push_back(checked_int(value, "eos token", 0, vocabulary - 1));
    }
    std::sort(eos.begin(), eos.end());

    const auto* ids = static_cast<const std::int64_t*>(prompt.data());
    std::vector<std::int64_t> tokens(ids, ids + prompt.shape(0));
    tokens.reserve(static_cast<std::size_t>(prompt.shape(0) + budget));
    for (const auto id : tokens) {
        if (id < 0 || id >= vocabulary) {
            throw py::value_error("prompt token is outside the vocabulary");
        }
    }

    auto query = prompt;
    if constexpr (Profile) {
        if (budget != 0) timing->prefill_start = GenerationTiming::Clock::now();
    }
    for (std::int64_t i = 0; i < budget; ++i) {
        const auto output = forward_step(query);
        if (!py::isinstance<py::array>(output)) {
            throw py::type_error("forward_step must return a NumPy array");
        }
        const auto logits = py::reinterpret_borrow<py::array>(output);
        if (logits.ndim() != 1 || logits.shape(0) != vocabulary ||
            !logits.dtype().is(py::dtype::of<float>()) ||
            (logits.flags() & py::array::c_style) == 0 || !aligned<float>(logits)) {
            throw py::value_error("forward_step must return aligned contiguous float32 [vocab_size]");
        }
        const auto* values = static_cast<const float*>(logits.data());
        std::int64_t best = 0;
        bool finite = true;
        {
            py::gil_scoped_release release;
            for (std::int64_t id = 0; id < vocabulary; ++id) {
                if (!std::isfinite(values[id])) {
                    finite = false;
                    break;
                }
                if (values[id] > values[best]) {
                    best = id;
                }
            }
        }
        if (!finite) {
            throw py::value_error("forward_step returned non-finite logits");
        }
        tokens.push_back(best);
        const bool finished = i + 1 == budget || std::binary_search(eos.begin(), eos.end(), best);
        if constexpr (Profile) {
            if (i == 0 || finished) {
                const auto selected = GenerationTiming::Clock::now();
                if (i == 0) timing->first_token = selected;
                if (finished) timing->last_token = selected;
            }
        }
        if (finished) break;
        py::array_t<std::int64_t> next(py::ssize_t{1});
        *next.mutable_data() = best;
        query = std::move(next);
    }
    py::array_t<std::int64_t> result({py::ssize_t{1}, static_cast<py::ssize_t>(tokens.size())});
    std::memcpy(result.mutable_data(), tokens.data(), tokens.size() * sizeof(std::int64_t));
    if constexpr (Profile) timing->end = GenerationTiming::Clock::now();
    return result;
}

py::array_t<std::int64_t> greedy_decode(const py::array& prompt, py::handle budget,
                                        py::handle vocabulary, const py::tuple& eos_ids,
                                        const py::function& forward_step) {
    return greedy_decode_impl(prompt, budget, vocabulary, eos_ids, forward_step, nullptr);
}

py::tuple greedy_decode_profiled(const py::array& prompt, py::handle budget, py::handle vocabulary,
                                const py::tuple& eos_ids, const py::function& forward_step) {
    GenerationTiming timing;
    auto ids = greedy_decode_impl<true>(prompt, budget, vocabulary, eos_ids, forward_step, &timing);
    return py::make_tuple(std::move(ids), timing.report());
}

}  // namespace

void bind_qwen_decode(py::module_& module) {
    module.def("qwen2_greedy_decode", &greedy_decode, py::arg("prompt").noconvert(),
               py::arg("max_new_tokens"), py::arg("vocab_size"), py::arg("eos_ids").noconvert(),
               py::arg("forward_step"), "Prefill once, then call a native forward step per generated token.");
    module.def("qwen2_greedy_decode_profiled", &greedy_decode_profiled, py::arg("prompt").noconvert(),
               py::arg("max_new_tokens"), py::arg("vocab_size"), py::arg("eos_ids").noconvert(),
               py::arg("forward_step"), "Collect host-observed first and last token selection timings.");
}
}  // namespace shieldtorch
