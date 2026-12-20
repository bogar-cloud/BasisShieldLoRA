#pragma once

#include <pybind11/pybind11.h>

#include <chrono>
#include <optional>

namespace shieldtorch {

// Host-observed boundaries. In CUDA the first and last token markers are
// recorded only after the existing stream wait makes the selected ID visible.
struct GenerationTiming {
    using Clock = std::chrono::steady_clock;
    using Time = Clock::time_point;

    Time start{}, end{};
    std::optional<Time> prefill_start, first_token, last_token;

    static double ms(Time a, Time b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }

    pybind11::dict report() const {
        namespace py = pybind11;
        const auto offset = [this](const std::optional<Time>& point) {
            return point ? py::object(py::float_(ms(start, *point))) : py::object(py::none());
        };
        const auto duration = [](const std::optional<Time>& a, const std::optional<Time>& b) {
            return (a && b) ? py::object(py::float_(ms(*a, *b))) : py::object(py::none());
        };
        py::dict out;
        out["prefill_start_ms"] = offset(prefill_start);
        out["prefill_ms"] = duration(prefill_start, first_token);
        out["decode_start_ms"] = offset(first_token);
        out["decode_ms"] = duration(first_token, last_token);
        out["ttft_ms"] = offset(first_token);
        out["generation_ms"] = ms(start, end);
        return out;
    }
};

} // namespace shieldtorch
