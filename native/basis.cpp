#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "include/shieldtorch/input_basis_view.hpp"

#include "sha256_platform.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace shieldtorch {
namespace {

constexpr std::size_t kDigestBytes = 32;
constexpr std::uint64_t kMaxWidth = 1U << 20;
constexpr std::string_view kDomain = "shieldtorch.input-basis.v1";
constexpr std::string_view kQwenVocabDomain = "shieldtorch.qwen2.vocab-layout.v1";
constexpr std::string_view kQwenVocabTagDomain = "shieldtorch.qwen2.vocab-key-tag.v1";

std::uint64_t uint64_arg(const py::object& value, const char* name) {
    if (!PyLong_CheckExact(value.ptr())) {
        throw py::type_error(std::string(name) + " must be a built-in int");
    }
    const auto parsed = PyLong_AsUnsignedLongLong(value.ptr());
    if (PyErr_Occurred()) {
        PyErr_Clear();
        throw py::value_error(std::string(name) + " is outside the uint64 range");
    }
    static_assert(std::numeric_limits<unsigned long long>::digits >= 64);
    if (parsed > std::numeric_limits<std::uint64_t>::max()) {
        throw py::value_error(std::string(name) + " is outside the uint64 range");
    }
    return static_cast<std::uint64_t>(parsed);
}

std::size_t checked_width(std::uint64_t width) {
    if (width == 0 || width > kMaxWidth) {
        throw py::value_error("basis width must be between 1 and 1048576");
    }
    return static_cast<std::size_t>(width);
}

unsigned char hex_nibble(char value) {
    if ('0' <= value && value <= '9') {
        return static_cast<unsigned char>(value - '0');
    }
    if ('a' <= value && value <= 'f') {
        return static_cast<unsigned char>(value - 'a' + 10);
    }
    throw py::value_error("source_digest_hex must contain 64 lowercase SHA-256 hex digits");
}

std::array<unsigned char, kDigestBytes> decode_digest(const py::object& value) {
    if (!PyUnicode_CheckExact(value.ptr())) {
        throw py::type_error("source_digest_hex must be a built-in str");
    }
    const auto hex = value.cast<std::string>();
    if (hex.size() != kDigestBytes * 2) {
        throw py::value_error("source_digest_hex must contain 64 lowercase SHA-256 hex digits");
    }
    std::array<unsigned char, kDigestBytes> result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
        const auto high = hex_nibble(hex[2 * i]);
        const auto low = hex_nibble(hex[2 * i + 1]);
        result[i] = static_cast<unsigned char>((high << 4U) | low);
    }
    return result;
}

void append_uint64(std::vector<unsigned char>& output, std::uint64_t value) {
    for (std::size_t i = 0; i < sizeof(value); ++i) {
        output.push_back(static_cast<unsigned char>(value & 0xFFU));
        value >>= 8U;
    }
}

struct PrngSeedMaterial {
    detail::Sha256Digest digest{};
    std::array<std::uint32_t, kDigestBytes / sizeof(std::uint32_t)> words{};

    ~PrngSeedMaterial() {
        detail::cleanse(digest.data(), digest.size());
        detail::cleanse(words.data(), sizeof(words));
    }
};

std::mt19937_64 seeded_generator(std::size_t width, const py::object& key,
                                const py::object& digest_hex, std::uint64_t slot) {
    if (!PyBytes_CheckExact(key.ptr())) {
        throw py::type_error("key_bytes must be raw bytes");
    }
    const auto key_size = PyBytes_GET_SIZE(key.ptr());
    if (key_size < 32 || key_size > 4096) {
        throw py::value_error("key_bytes must contain between 32 and 4096 bytes");
    }
    const auto digest = decode_digest(digest_hex);

    // Hash the prepack source manifest, never the serialized arena that this
    // basis may help produce. The public domain and fixed-width encodings pin
    // a repeatable versioned input to the mathematical change of coordinates.
    std::vector<unsigned char> data(kDomain.begin(), kDomain.end());
    data.reserve(kDomain.size() + 1 + kDigestBytes + 16);
    data.push_back(0);
    data.insert(data.end(), digest.begin(), digest.end());
    append_uint64(data, slot);
    append_uint64(data, static_cast<std::uint64_t>(width));

    PrngSeedMaterial derived;
    detail::hmac_sha256(reinterpret_cast<const unsigned char*>(PyBytes_AS_STRING(key.ptr())),
                        static_cast<std::size_t>(key_size), data.data(), data.size(), derived.digest);
    for (std::size_t i = 0; i < derived.words.size(); ++i) {
        std::uint32_t word = 0;
        for (std::size_t j = 0; j < sizeof(word); ++j) {
            word |= static_cast<std::uint32_t>(derived.digest[i * sizeof(word) + j]) << (8U * j);
        }
        derived.words[i] = word;
    }
    // The generator only chooses coordinates and rotation angles. It is not
    // an encryption primitive and does not provide weight confidentiality.
    std::seed_seq seeds(derived.words.begin(), derived.words.end());
    return std::mt19937_64(seeds);
}

std::uint64_t uniform_below(std::mt19937_64& rng, std::uint64_t limit) {
    // Use fixed integer sampling rather than implementation-defined mappings
    // from standard-library distributions. Unsigned arithmetic wraps exactly.
    const auto threshold = (std::uint64_t{0} - limit) % limit;
    for (;;) {
        const auto draw = static_cast<std::uint64_t>(rng());
        if (draw >= threshold) {
            return draw % limit;
        }
    }
}

class InputBasis {
public:
    InputBasis(std::size_t width, const py::object& key, const py::object& digest,
               std::uint64_t slot) : width_(width) {
        auto rng = seeded_generator(width, key, digest, slot);
        py::gil_scoped_release release;
        permutation_.resize(width);
        std::iota(permutation_.begin(), permutation_.end(), std::size_t{0});
        for (auto bound = width; bound > 1; --bound) {
            const auto j = static_cast<std::size_t>(uniform_below(rng, bound));
            std::swap(permutation_[bound - 1], permutation_[j]);
        }
        rotations_.reserve(width / 2);
        for (std::size_t i = 0; i < width / 2; ++i) {
            const auto fraction = static_cast<double>(rng() >> 11U) * 0x1p-53;
            const double tangent_half_angle = fraction - 0.5;
            const double square = tangent_half_angle * tangent_half_angle;
            // Cayley transform of a real 2x2 skew-symmetric block.
            rotations_.push_back({(1.0 - square) / (1.0 + square),
                                  (2.0 * tangent_half_angle) / (1.0 + square)});
        }
    }

    std::size_t width() const noexcept { return width_; }
    NativeInputBasisView view() const noexcept { return {permutation_, rotations_}; }

    py::array_t<float> apply(const py::array& x) const {
        if (!x.dtype().is(py::dtype::of<float>())) {
            throw py::type_error("x must have native-endian float32 dtype");
        }
        if ((x.flags() & py::array::c_style) == 0) {
            throw py::value_error("x must be C-contiguous");
        }
        if (x.ndim() < 1 || x.shape(x.ndim() - 1) != static_cast<py::ssize_t>(width_)) {
            throw py::value_error("the final x axis must match the input basis width");
        }
        const auto rows = static_cast<std::size_t>(x.size()) / width_;
        const auto* input = static_cast<const float*>(x.data());
        if (rows != 0 && reinterpret_cast<std::uintptr_t>(input) % alignof(float) != 0) {
            throw py::value_error("x must be aligned for float32");
        }
        std::vector<py::ssize_t> shape(x.shape(), x.shape() + x.ndim());
        py::array_t<float> result(shape);
        auto* output = result.mutable_data();
        {
            // The caller must not mutate x while native code is reading it.
            py::gil_scoped_release release;
            for (std::size_t row = 0; row < rows; ++row) {
                const auto* src = input + row * width_;
                auto* dst = output + row * width_;
                for (std::size_t i = 0; i < rotations_.size(); ++i) {
                    const std::size_t k = 2 * i;
                    const auto a = static_cast<double>(src[permutation_[k]]);
                    const auto b = static_cast<double>(src[permutation_[k + 1]]);
                    if (!std::isfinite(a) || !std::isfinite(b)) {
                        throw std::invalid_argument("x must contain finite values");
                    }
                    const auto [c, s] = rotations_[i];
                    dst[k] = checked_float(c * a - s * b);
                    dst[k + 1] = checked_float(s * a + c * b);
                }
                if (width_ % 2 != 0) {
                    const auto tail = src[permutation_.back()];
                    if (!std::isfinite(tail)) {
                        throw std::invalid_argument("x must contain finite values");
                    }
                    dst[width_ - 1] = tail;
                }
            }
        }
        return result;
    }

private:
    static float checked_float(double value) {
        if (std::abs(value) > std::numeric_limits<float>::max()) {
            throw std::overflow_error("transformed value exceeds the float32 range");
        }
        return static_cast<float>(value);
    }

    std::size_t width_;
    std::vector<std::size_t> permutation_;
    std::vector<NativeBasisRotation> rotations_;
};

py::array_t<float> apply_input_basis(const py::array& x, const py::object& key,
                                    const py::object& digest, const py::object& slot) {
    if (x.ndim() < 1 || x.shape(x.ndim() - 1) <= 0) {
        throw py::value_error("x must have a positive final axis");
    }
    const auto width = checked_width(static_cast<std::uint64_t>(x.shape(x.ndim() - 1)));
    return InputBasis(width, key, digest, uint64_arg(slot, "slot")).apply(x);
}

struct QwenVocabInput {
    std::size_t width;
    const unsigned char* key;
    std::size_t key_size;
    std::vector<unsigned char> message;
};

QwenVocabInput qwen_vocab_input(const py::object& width, const py::object& key,
                                const py::object& digest_hex, std::string_view domain) {
    const auto parsed_width = uint64_arg(width, "vocab_size");
    if (parsed_width == 0 || parsed_width > kMaxWidth) {
        throw py::value_error("vocab_size must be between 1 and 1048576");
    }
    if (!PyBytes_CheckExact(key.ptr())) {
        throw py::type_error("key_bytes must be raw bytes");
    }
    const auto key_size = PyBytes_GET_SIZE(key.ptr());
    if (key_size < 32 || key_size > 4096) {
        throw py::value_error("key_bytes must contain between 32 and 4096 bytes");
    }
    const auto digest = decode_digest(digest_hex);

    std::vector<unsigned char> message(domain.begin(), domain.end());
    message.reserve(domain.size() + 1 + kDigestBytes + 2 * sizeof(std::uint64_t));
    message.push_back(0);
    message.insert(message.end(), digest.begin(), digest.end());
    append_uint64(message, parsed_width);
    return {static_cast<std::size_t>(parsed_width),
            reinterpret_cast<const unsigned char*>(PyBytes_AS_STRING(key.ptr())),
            static_cast<std::size_t>(key_size), std::move(message)};
}

struct CleansedDigest {
    detail::Sha256Digest digest{};
    ~CleansedDigest() { detail::cleanse(digest.data(), digest.size()); }
};

class QwenVocabDraws {
public:
    explicit QwenVocabDraws(QwenVocabInput& input) : input_(input) {
        input_.message.resize(input_.message.size() + sizeof(counter_));
    }

    std::uint64_t below(std::uint64_t bound) {
        const auto threshold = (std::uint64_t{0} - bound) % bound;
        for (;;) {
            const auto draw = next();
            if (draw >= threshold) return draw % bound;
        }
    }

private:
    std::uint64_t next() {
        if (offset_ == kDigestBytes) {
            if (counter_ == std::numeric_limits<std::uint64_t>::max()) {
                throw std::overflow_error("vocabulary permutation draw counter exhausted");
            }
            auto counter = counter_++;
            auto* encoded = input_.message.data() + input_.message.size() - sizeof(counter);
            for (std::size_t i = 0; i < sizeof(counter); ++i) {
                encoded[i] = static_cast<unsigned char>(counter & 0xFFU);
                counter >>= 8U;
            }
            detail::hmac_sha256(input_.key, input_.key_size, input_.message.data(),
                                input_.message.size(), output_.digest);
            offset_ = 0;
        }
        std::uint64_t value = 0;
        for (std::size_t i = 0; i < sizeof(value); ++i) {
            value |= static_cast<std::uint64_t>(output_.digest[offset_++]) << (8U * i);
        }
        return value;
    }

    QwenVocabInput& input_;
    CleansedDigest output_;
    std::uint64_t counter_ = 0;
    std::size_t offset_ = kDigestBytes;
};

py::array_t<std::int64_t> qwen_vocab_permutation(const py::object& width,
                                               const py::object& key,
                                               const py::object& digest_hex) {
    auto input = qwen_vocab_input(width, key, digest_hex, kQwenVocabDomain);
    QwenVocabDraws rng(input);
    py::array_t<std::int64_t> permutation(static_cast<py::ssize_t>(input.width));
    auto* tau = permutation.mutable_data();
    {
        // The py::object arguments keep the immutable key alive for the call.
        py::gil_scoped_release release;
        std::iota(tau, tau + input.width, std::int64_t{0});
        for (auto bound = input.width; bound > 1; --bound) {
            const auto index = static_cast<std::size_t>(rng.below(bound));
            std::swap(tau[bound - 1], tau[index]);
        }
    }
    permutation.attr("setflags")(false);
    return permutation;
}

std::string qwen_vocab_key_tag(const py::object& width, const py::object& key,
                               const py::object& digest_hex) {
    auto input = qwen_vocab_input(width, key, digest_hex, kQwenVocabTagDomain);
    CleansedDigest tag;
    detail::hmac_sha256(input.key, input.key_size, input.message.data(),
                        input.message.size(), tag.digest);
    constexpr char digits[] = "0123456789abcdef";
    std::string hex;
    hex.reserve(2 * tag.digest.size());
    for (const auto byte : tag.digest) {
        hex.push_back(digits[byte >> 4U]);
        hex.push_back(digits[byte & 0x0FU]);
    }
    return hex;
}

template <typename Scalar>
const Scalar* vocab_array_data(const py::array& array, const char* name, const char* dtype) {
    if (!array.dtype().is(py::dtype::of<Scalar>())) {
        throw py::type_error(std::string(name) + " must have native-endian " + dtype + " dtype");
    }
    if ((array.flags() & py::array::c_style) == 0) {
        throw py::value_error(std::string(name) + " must be C-contiguous");
    }
    const auto* data = static_cast<const Scalar*>(array.data());
    if (array.size() != 0 && reinterpret_cast<std::uintptr_t>(data) % alignof(Scalar) != 0) {
        throw py::value_error(std::string(name) + " must be aligned for " + dtype);
    }
    return data;
}

class QwenVocabularyLayout {
public:
    QwenVocabularyLayout(const py::array& map, const py::object& vocab_size) {
        const auto width = uint64_arg(vocab_size, "vocab_size");
        if (width == 0 || width > kMaxWidth) {
            throw py::value_error("vocab_size must be between 1 and 1048576");
        }
        const auto* input = vocab_array_data<std::int64_t>(map, "vocabulary map", "int64");
        if (map.ndim() != 1 || map.shape(0) != static_cast<py::ssize_t>(width)) {
            throw py::value_error("vocabulary map must be one-dimensional with vocab_size entries");
        }
        logical_to_physical_.resize(static_cast<std::size_t>(width));
        std::vector<bool> seen(logical_to_physical_.size());
        for (std::size_t i = 0; i < logical_to_physical_.size(); ++i) {
            const auto row = input[i];
            if (row < 0 || static_cast<std::uint64_t>(row) >= width || seen[static_cast<std::size_t>(row)]) {
                throw py::value_error("vocabulary map must be a bijection of physical rows");
            }
            seen[static_cast<std::size_t>(row)] = true;
            logical_to_physical_[i] = static_cast<std::uint32_t>(row);
        }
    }

    py::array_t<std::int64_t> map_ids(const py::array& logical_ids) const {
        const auto* input = vocab_array_data<std::int64_t>(logical_ids, "logical IDs", "int64");
        if (logical_ids.ndim() != 1) {
            throw py::value_error("logical IDs must be one-dimensional");
        }
        py::array_t<std::int64_t> result(logical_ids.shape(0));
        auto* output = result.mutable_data();
        for (py::ssize_t i = 0; i < logical_ids.shape(0); ++i) {
            const auto id = input[i];
            if (id < 0 || static_cast<std::uint64_t>(id) >= logical_to_physical_.size()) {
                throw py::value_error("logical ID is outside the vocabulary");
            }
            output[i] = logical_to_physical_[static_cast<std::size_t>(id)];
        }
        return result;
    }

    py::array_t<float> restore_logits(const py::array& physical_logits) const {
        const auto* input = vocab_array_data<float>(physical_logits, "physical logits", "float32");
        const auto width = logical_to_physical_.size();
        if (physical_logits.ndim() != 2 || physical_logits.shape(1) != static_cast<py::ssize_t>(width)) {
            throw py::value_error("physical logits must have shape [rows, vocab_size]");
        }
        const auto rows = static_cast<std::size_t>(physical_logits.shape(0));
        py::array_t<float> result({physical_logits.shape(0), static_cast<py::ssize_t>(width)});
        auto* output = result.mutable_data();
        {
            // Callers must not mutate the source array while the copy runs.
            py::gil_scoped_release release;
            for (std::size_t row = 0; row < rows; ++row) {
                for (std::size_t id = 0; id < width; ++id) {
                    output[row * width + id] = input[row * width + logical_to_physical_[id]];
                }
            }
        }
        return result;
    }

private:
    // The verified map is copied once and never exposed as a Python object.
    // This is a layout transform, not an isolation boundary.
    std::vector<std::uint32_t> logical_to_physical_;
};

} // namespace

NativeInputBasisView input_basis_view(py::handle basis) {
    return basis.cast<const InputBasis&>().view();
}

void bind_basis(py::module_& module) {
    py::class_<InputBasis>(module, "InputBasis",
        "Immutable keyed input coordinates, reusable for CPU FP32 linear algebra.")
        .def(py::init([](const py::object& width, const py::object& key,
                        const py::object& digest, const py::object& slot) {
            return InputBasis(checked_width(uint64_arg(width, "width")),
                              key, digest, uint64_arg(slot, "slot"));
        }), py::arg("width"), py::arg("key_bytes"), py::arg("source_digest_hex"), py::arg("slot"))
        .def_property_readonly("width", &InputBasis::width)
        .def("apply", &InputBasis::apply, py::arg("x").noconvert(),
             "Map the final axis of a contiguous CPU float32 NumPy array.");
    module.def("apply_input_basis", &apply_input_basis, py::arg("x").noconvert(),
               py::arg("key_bytes"), py::arg("source_digest_hex"), py::arg("slot"),
               "Apply the same deterministic input basis to a weight or activation array.");
    py::class_<QwenVocabularyLayout>(module, "_Qwen2VocabularyLayout",
        "Private, immutable CPU vocabulary row layout.")
        .def(py::init<const py::array&, const py::object&>(),
             py::arg("map").noconvert(), py::arg("vocab_size"))
        .def("map_ids", &QwenVocabularyLayout::map_ids, py::arg("logical_ids").noconvert())
        .def("restore_logits", &QwenVocabularyLayout::restore_logits, py::arg("physical_logits").noconvert());
    module.def("_qwen2_vocab_permutation", &qwen_vocab_permutation,
               py::arg("vocab_size"), py::arg("key_bytes"), py::arg("source_digest_hex"),
               "Derive a deterministic logical-to-physical vocabulary row layout.");
    module.def("_qwen2_vocab_key_tag", &qwen_vocab_key_tag,
               py::arg("vocab_size"), py::arg("key_bytes"), py::arg("source_digest_hex"),
               "Derive a layout key confirmation tag for trusted bundle metadata.");
}

} // namespace shieldtorch
