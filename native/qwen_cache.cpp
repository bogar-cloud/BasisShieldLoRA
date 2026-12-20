#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace shieldtorch {
namespace {

constexpr std::size_t kMaxLayers = 1024;
constexpr std::size_t kMaxTokens = 1U << 20;
constexpr std::size_t kMaxWidth = 4096;
constexpr std::uint64_t kMaxBytes = UINT64_C(2) << 30;
static_assert(sizeof(float) == 4);

std::size_t parse_index(py::handle value, const char* name, std::size_t max,
                        std::size_t min = 0) {
    if (!PyLong_CheckExact(value.ptr())) {
        throw py::type_error(std::string(name) + " must be an integer");
    }
    const auto raw = PyLong_AsUnsignedLongLong(value.ptr());
    if (PyErr_Occurred()) {
        if (!PyErr_ExceptionMatches(PyExc_OverflowError)) throw py::error_already_set();
        PyErr_Clear();
        throw py::value_error(std::string(name) + " is outside the supported range");
    }
    if (raw < min || raw > max) {
        throw py::value_error(std::string(name) + " is outside the supported range");
    }
    return static_cast<std::size_t>(raw);
}

class Qwen2KVCache {
public:
    Qwen2KVCache(py::handle num_layers, py::handle max_tokens, py::handle kv_heads,
                 py::handle head_dim)
        : num_layers_(parse_index(num_layers, "num_layers", kMaxLayers, 1)),
          max_tokens_(parse_index(max_tokens, "max_tokens", kMaxTokens, 1)),
          kv_heads_(parse_index(kv_heads, "kv_heads", kMaxWidth, 1)),
          head_dim_(parse_index(head_dim, "head_dim", kMaxWidth, 1)),
          items_per_token_(kv_heads_ * head_dim_) {
        const auto cap = kMaxBytes / (2 * sizeof(float));
        if (max_tokens_ > cap / items_per_token_ / num_layers_) {
            throw py::value_error("KV-cache exceeds the 2 GiB capacity limit");
        }
        items_per_buffer_ = max_tokens_ * items_per_token_;
        layers_.resize(num_layers_);
    }

    [[nodiscard]] std::size_t length(py::handle layer) const { return entry(layer).length; }

    [[nodiscard]] py::tuple view(py::handle layer, py::handle owner) const {
        const auto& item = entry(layer);
        return prefix(item.length, item.keys.get(), item.values.get(), owner);
    }

    py::tuple append(py::handle layer, py::handle position, const py::array& keys,
                     const py::array& values, py::handle owner) {
        auto& item = layers_[layer_index(layer)];
        const auto offset = parse_index(position, "position", max_tokens_);
        if (offset != item.length) {
            throw py::value_error("position must equal the current layer length");
        }
        const auto count = validate_array(keys, "keys");
        if (validate_array(values, "values") != count) {
            throw py::value_error("keys and values must have the same token count");
        }
        if (count > max_tokens_ - offset) {
            throw py::value_error("append exceeds KV-cache token capacity");
        }
        if (count == 0) return prefix(offset, item.keys.get(), item.values.get(), owner);

        // Allocate on first use, but do not mutate cache state until both
        // buffers and both Python views exist. Keep the GIL for this copy so
        // simultaneous Python calls cannot interleave layer commits.
        std::unique_ptr<float[]> next_keys;
        std::unique_ptr<float[]> next_values;
        if (!item.keys) {
            next_keys = std::make_unique_for_overwrite<float[]>(items_per_buffer_);
            next_values = std::make_unique_for_overwrite<float[]>(items_per_buffer_);
        }
        auto* keys_target = next_keys ? next_keys.get() : item.keys.get();
        auto* values_target = next_values ? next_values.get() : item.values.get();
        auto output = prefix(offset + count, keys_target, values_target, owner);
        const auto start = offset * items_per_token_;
        const auto bytes = count * items_per_token_ * sizeof(float);
        std::memmove(keys_target + start, keys.data(), bytes);
        std::memmove(values_target + start, values.data(), bytes);
        if (next_keys) {
            item.keys = std::move(next_keys);
            item.values = std::move(next_values);
        }
        item.length = offset + count;
        return output;
    }

private:
    struct Layer {
        std::unique_ptr<float[]> keys;
        std::unique_ptr<float[]> values;
        std::size_t length = 0;
    };

    [[nodiscard]] std::size_t layer_index(py::handle layer) const {
        if (!PyLong_CheckExact(layer.ptr())) throw py::type_error("layer must be an integer");
        const auto raw = PyLong_AsUnsignedLongLong(layer.ptr());
        if (PyErr_Occurred()) {
            if (!PyErr_ExceptionMatches(PyExc_OverflowError)) throw py::error_already_set();
            PyErr_Clear();
            throw py::index_error("layer is out of range");
        }
        if (raw >= num_layers_) throw py::index_error("layer is out of range");
        return static_cast<std::size_t>(raw);
    }

    [[nodiscard]] const Layer& entry(py::handle layer) const { return layers_[layer_index(layer)]; }

    [[nodiscard]] std::size_t validate_array(const py::array& array, const char* name) const {
        if (!array.dtype().is(py::dtype::of<float>())) {
            throw py::type_error(std::string(name) + " must have native-endian float32 dtype");
        }
        if (array.ndim() != 3 || array.shape(1) != static_cast<py::ssize_t>(kv_heads_) ||
            array.shape(2) != static_cast<py::ssize_t>(head_dim_)) {
            throw py::value_error(std::string(name) + " must have shape [tokens, kv_heads, head_dim]");
        }
        if ((array.flags() & py::array::c_style) == 0) {
            throw py::value_error(std::string(name) + " must be C-contiguous");
        }
        if (array.size() != 0 && reinterpret_cast<std::uintptr_t>(array.data()) % alignof(float) != 0) {
            throw py::value_error(std::string(name) + " must be aligned for float32");
        }
        return static_cast<std::size_t>(array.shape(0));
    }

    [[nodiscard]] py::tuple prefix(std::size_t length, const float* keys, const float* values,
                                   py::handle owner) const {
        static constexpr float kEmpty = 0;
        const std::array<py::ssize_t, 3> shape{
            static_cast<py::ssize_t>(length), static_cast<py::ssize_t>(kv_heads_),
            static_cast<py::ssize_t>(head_dim_)};
        const std::array<py::ssize_t, 3> strides{
            static_cast<py::ssize_t>(items_per_token_ * sizeof(float)),
            static_cast<py::ssize_t>(head_dim_ * sizeof(float)), sizeof(float)};
        py::array_t<float> k(shape, strides, keys ? keys : &kEmpty, owner);
        py::array_t<float> v(shape, strides, values ? values : &kEmpty, owner);
        k.attr("setflags")(py::arg("write") = false);
        v.attr("setflags")(py::arg("write") = false);
        return py::make_tuple(std::move(k), std::move(v));
    }

    const std::size_t num_layers_;
    const std::size_t max_tokens_;
    const std::size_t kv_heads_;
    const std::size_t head_dim_;
    const std::size_t items_per_token_;
    std::size_t items_per_buffer_ = 0;
    std::vector<Layer> layers_;
};

}  // namespace

void bind_qwen_cache(py::module_& module) {
    py::class_<Qwen2KVCache>(module, "Qwen2KVCache",
        "Single-request CPU FP32 KV-cache; each layer appends at its current length.")
        .def(py::init<py::handle, py::handle, py::handle, py::handle>(),
             py::arg("num_layers"), py::arg("max_tokens"), py::arg("kv_heads"), py::arg("head_dim"))
        .def("length", &Qwen2KVCache::length, py::arg("layer"))
        .def("view", [](py::object self, py::handle layer) {
            return self.cast<const Qwen2KVCache&>().view(layer, self);
        }, py::arg("layer"), "Return two read-only views pinned to the current snapshot length.")
        .def("append", [](py::object self, py::handle layer, py::handle position,
                          const py::array& keys, const py::array& values) {
            return self.cast<Qwen2KVCache&>().append(layer, position, keys, values, self);
        }, py::arg("layer"), py::arg("position"), py::arg("keys").noconvert(),
           py::arg("values").noconvert(), "Append CPU float32 keys and values and return the new prefix views.");
}

}  // namespace shieldtorch
