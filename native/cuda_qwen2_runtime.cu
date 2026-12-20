#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "include/shieldtorch/cuda_qwen2_kernels.hpp"
#include "include/shieldtorch/generation_timing.hpp"
#include "include/shieldtorch/input_basis_view.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace shieldtorch {
namespace {

namespace kernels = cuda_qwen2;
constexpr std::size_t kMaxLogits = 1U << 27;
constexpr int kMaxWidth = 131072;
constexpr int kMaxVocabulary = 1048576;
constexpr int kMaxPositions = 262144;
constexpr int kMaxHeads = 1024;
constexpr int kMaxHeadWidth = 4096;
constexpr py::ssize_t kMaxLayers = 128;
static_assert(sizeof(__half) == sizeof(std::uint16_t));
static_assert(std::endian::native == std::endian::little, "native CUDA arena requires a little-endian host");

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void check_blas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " (cuBLAS status " +
                                 std::to_string(static_cast<int>(status)) + ")");
    }
}

// CUDA's current device is per host thread. In particular construction,
// inference and Python ownership cleanup need not run on the same thread.
class DeviceScope {
public:
    explicit DeviceScope(int device) {
        check_cuda(cudaGetDevice(&previous_), "query CUDA device");
        if (previous_ != device) {
            check_cuda(cudaSetDevice(device), "select CUDA device");
            switched_ = true;
        }
    }

    ~DeviceScope() { if (switched_) (void)cudaSetDevice(previous_); }
    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;

private:
    int previous_ = 0;
    bool switched_ = false;
};

template <typename Cleanup>
void cleanup_on_device(int device, Cleanup cleanup) noexcept {
    int previous = 0;
    if (cudaGetDevice(&previous) != cudaSuccess) return;
    if (previous != device && cudaSetDevice(device) != cudaSuccess) return;
    cleanup();
    if (previous != device) (void)cudaSetDevice(previous);
}

class Allocation {
public:
    explicit Allocation(int device) : device_(device) {}
    Allocation(const Allocation&) = delete;
    Allocation& operator=(const Allocation&) = delete;

    ~Allocation() {
        if (ptr_) cleanup_on_device(device_, [this] { (void)cudaFree(ptr_); });
    }

    // One allocation per buffer, already under a matching DeviceScope.
    void allocate(std::size_t bytes, const char* operation) {
        if (bytes != 0) check_cuda(cudaMalloc(&ptr_, bytes), operation);
    }
    void upload(const void* data, std::size_t bytes, cudaStream_t stream, const char* operation) {
        if (bytes == 0) return;
        allocate(bytes, operation);
        check_cuda(cudaMemcpyAsync(ptr_, data, bytes, cudaMemcpyHostToDevice, stream), operation);
        // The upload inputs may live in pageable host storage or temporary
        // vectors. Wait before releasing those owners (model binding only).
        check_cuda(cudaStreamSynchronize(stream), operation);
    }

    template <class T = void>
    T* get() noexcept { return static_cast<T*>(ptr_); }
    template <class T = void>
    const T* get() const noexcept { return static_cast<const T*>(ptr_); }

private:
    int device_;
    void* ptr_ = nullptr;
};

class Commands {
public:
    explicit Commands(int device) : device_(device) {
        check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "create Qwen2 CUDA stream");
        try {
            check_blas(cublasCreate(&blas_), "create Qwen2 cuBLAS context");
            check_blas(cublasSetStream(blas_, stream_), "select Qwen2 cuBLAS stream");
            check_blas(cublasSetPointerMode(blas_, CUBLAS_POINTER_MODE_HOST), "select cuBLAS host scalar mode");
            check_blas(cublasSetMathMode(blas_, CUBLAS_DEFAULT_MATH), "select cuBLAS math mode");
            check_blas(cublasSetAtomicsMode(blas_, CUBLAS_ATOMICS_NOT_ALLOWED), "disable cuBLAS atomics");
        } catch (...) {
            if (blas_) (void)cublasDestroy(blas_);
            (void)cudaStreamDestroy(stream_);
            throw;
        }
    }
    Commands(const Commands&) = delete;
    Commands& operator=(const Commands&) = delete;

    ~Commands() {
        cleanup_on_device(device_, [this] {
            (void)cublasDestroy(blas_);
            (void)cudaStreamDestroy(stream_);
        });
    }

    cudaStream_t stream() const noexcept { return stream_; }
    cublasHandle_t blas() const noexcept { return blas_; }
    void wait() const { check_cuda(cudaStreamSynchronize(stream_), "finish Qwen2 CUDA inference"); }

private:
    int device_;
    cudaStream_t stream_ = nullptr;
    cublasHandle_t blas_ = nullptr;
};

std::size_t checked_product(std::size_t a, std::size_t b) {
    constexpr auto max = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (b != 0 && a > max / b) throw std::invalid_argument("Qwen2 CUDA workspace extent is too large");
    return a * b;
}
std::size_t checked_add(std::size_t a, std::size_t b) {
    constexpr auto max = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (b > max || a > max - b) throw std::invalid_argument("Qwen2 CUDA workspace extent is too large");
    return a + b;
}
std::int64_t integer(py::handle value, const char* field, std::int64_t lower, std::int64_t upper) {
    if (!PyLong_CheckExact(value.ptr())) throw py::type_error(std::string(field) + " must be an integer");
    const auto out = value.cast<std::int64_t>();
    if (out < lower || out > upper) throw py::value_error(std::string(field) + " is out of range");
    return out;
}
int dimension(const py::dict& config, const char* field, int maximum) {
    return static_cast<int>(integer(config[field], field, 1, maximum));
}
float positive(const py::dict& config, const char* field) {
    const auto value = config[field];
    if (!PyLong_CheckExact(value.ptr()) && !PyFloat_CheckExact(value.ptr())) {
        throw py::type_error(std::string(field) + " must be numeric");
    }
    const auto converted = static_cast<float>(value.cast<double>());
    if (!std::isfinite(converted) || converted <= 0.0F) {
        throw py::value_error(std::string(field) + " must be positive and finite in float32");
    }
    return converted;
}
std::int64_t slot(py::handle value) {
    return integer(value, "Qwen2 tensor slot", 0, std::numeric_limits<std::int64_t>::max());
}
py::dict require_dict(py::handle value, const char* label) {
    if (!PyDict_CheckExact(value.ptr())) throw py::type_error(std::string(label) + " must be a dict");
    return py::reinterpret_borrow<py::dict>(value);
}

struct Permutation {
    std::vector<int> forward;
    std::vector<int> inverse;
    bool empty() const noexcept { return forward.empty(); }
};

Permutation get_permutation(py::handle value, int size, const char* label) {
    if (value.is_none()) return {};
    if (!py::isinstance<py::array>(value)) {
        throw py::type_error(std::string(label) + " must be a NumPy ndarray");
    }
    const auto array = py::reinterpret_borrow<py::array>(value);
    if (array.ndim() != 1 || array.shape(0) != size ||
        !array.dtype().is(py::dtype::of<std::int64_t>()) ||
        (array.flags() & py::array::c_style) == 0 ||
        reinterpret_cast<std::uintptr_t>(array.data()) % alignof(std::int64_t) != 0) {
        throw py::value_error(std::string(label) + " must be aligned, contiguous, native int64 with the expected length");
    }
    const auto n = static_cast<std::size_t>(size);
    const auto* raw = static_cast<const std::int64_t*>(array.data());
    Permutation result{std::vector<int>(n), std::vector<int>(n, -1)};
    for (int i = 0; i < size; ++i) {
        const auto mapped = raw[i];
        if (mapped < 0 || mapped >= size || result.inverse[mapped] >= 0) {
            throw py::value_error(std::string(label) + " must be a bijection");
        }
        result.forward[i] = static_cast<int>(mapped);
        result.inverse[mapped] = i;
    }
    return result;
}

struct Tensor {
    explicit Tensor(int device) : data(device) {}
    Allocation data;
    bool fp16 = false;
};

struct ProjectionBasis {
    explicit ProjectionBasis(int device) : permutation(device), rotations(device) {}
    Allocation permutation;
    Allocation rotations;
};

struct Projection {
    const Tensor* weight = nullptr;
    const Tensor* bias = nullptr;
    const ProjectionBasis* basis = nullptr;
    int input = 0;
    int output = 0;
};

struct Layer {
    const Tensor* input_norm;
    const Tensor* post_norm;
    Projection q, k, v, o, gate, up, down;
};

void require_finite_weights(const void* data, bool fp16, std::size_t count) {
    if (fp16) {
        const auto* raw = static_cast<const unsigned char*>(data);
        for (std::size_t i = 0; i < count; ++i) {
            if ((raw[2 * i + 1] & 0x7CU) == 0x7CU) {
                throw std::invalid_argument("Qwen2 CUDA weights must contain finite values");
            }
        }
        return;
    }
    const auto* raw = static_cast<const float*>(data);
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(raw[i])) throw std::invalid_argument("Qwen2 CUDA weights must contain finite values");
    }
}

__global__ void apply_existing_basis(const float* x, float* out, const std::uint32_t* permutation,
                                     const NativeBasisRotation* rotations, std::size_t count, int width) {
    const auto pairs = static_cast<std::size_t>((width + 1) / 2);
    for (auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const auto pair = index % pairs;
        const auto column = 2 * pair;
        const auto offset = (index / pairs) * static_cast<std::size_t>(width);
        const double a = x[offset + permutation[column]];
        if (column + 1 == static_cast<std::size_t>(width)) {
            out[offset + column] = static_cast<float>(a);
        } else {
            const double b = x[offset + permutation[column + 1]];
            const auto rotation = rotations[pair];
            // Match the existing CPU paired rotation and avoid a fused
            // multiply/add changing values near a later FP16 rounding point.
            out[offset + column] = static_cast<float>(
                __dsub_rn(__dmul_rn(rotation.cosine, a), __dmul_rn(rotation.sine, b)));
            out[offset + column + 1] = static_cast<float>(
                __dadd_rn(__dmul_rn(rotation.sine, a), __dmul_rn(rotation.cosine, b)));
        }
    }
}

struct Workspace {
    Workspace(int device, int prompt_rows, int token_count, int capacity, int hidden, int kv_width,
              std::size_t layer_count, int intermediate, int vocab, bool last_only, bool has_half,
              bool has_basis)
        : activation(device), cached(device), token_buffer(device), half_buffer(device),
          row_positions(device), key_rows(device), logical_token(device) {
        const auto hidden_n = checked_product(prompt_rows, hidden);
        const auto kv_n = checked_product(prompt_rows, kv_width);
        const auto mlp_n = checked_product(prompt_rows, intermediate);
        const auto activation_n = checked_product(prompt_rows, std::max(hidden, intermediate));
        const auto logit_n = checked_product(last_only ? 1 : prompt_rows, vocab);
        const auto scratch_n = has_basis ? activation_n : 0U;
        std::size_t offsets[11] = {};
        const std::size_t counts[] = {hidden_n, hidden_n, hidden_n, kv_n, kv_n, hidden_n, hidden_n,
                                      mlp_n, mlp_n, logit_n, scratch_n};
        std::size_t total = 0;
        for (std::size_t i = 0; i < std::size(counts); ++i) {
            offsets[i] = total;
            total = checked_add(total, counts[i]);
        }
        activation.allocate(checked_product(total, sizeof(float)), "allocate Qwen2 CUDA activations");
        auto* data = activation.get<float>();
        state = data + offsets[0];
        normalized = data + offsets[1];
        q = data + offsets[2];
        k = data + offsets[3];
        v = data + offsets[4];
        mixed = data + offsets[5];
        update = data + offsets[6];
        gate = data + offsets[7];
        up = data + offsets[8];
        logits = data + offsets[9];
        rotated = has_basis ? data + offsets[10] : nullptr;

        kv_layer_stride = checked_product(capacity, kv_width);
        const auto kv_total = checked_product(layer_count, kv_layer_stride);
        cached.allocate(checked_product(kv_total, 2 * sizeof(float)), "allocate Qwen2 CUDA KV cache");
        keys = cached.get<float>();
        values = keys + kv_total;

        token_buffer.allocate(checked_product(token_count, sizeof(std::int64_t)), "allocate Qwen2 CUDA tokens");
        ids = token_buffer.get<std::int64_t>();
        if (has_half) {
            half_buffer.allocate(checked_product(activation_n, sizeof(__half)), "allocate Qwen2 FP16 staging");
        }
    }

    void upload_order(const Permutation& order, cudaStream_t stream) {
        if (order.empty()) return;
        const auto bytes = checked_product(order.forward.size(), sizeof(int));
        row_positions.upload(order.forward.data(), bytes, stream, "upload Qwen2 prefill positions");
        key_rows.upload(order.inverse.data(), bytes, stream, "upload Qwen2 prefill cache map");
        prefill_rows = static_cast<int>(order.forward.size());
    }

    Allocation activation, cached, token_buffer, half_buffer;
    Allocation row_positions, key_rows, logical_token;
    int prefill_rows = 0;
    std::size_t kv_layer_stride;
    float *state, *normalized, *q, *k, *v, *mixed, *update, *gate, *up, *logits, *rotated;
    float *keys, *values;
    std::int64_t* ids;
};

class CudaQwen2 {
public:
    CudaQwen2(const py::dict& config, const py::dict& tensors, int device, const py::dict& bases,
              py::handle vocab_map)
        : device_(device), inverse_frequency_(device), logical_vocabulary_(device) {
        if (device_ < 0) throw py::value_error("CUDA device index must be nonnegative");
        if (config["architecture"].cast<std::string>() != "shieldtorch-qwen2-causal-v1") {
            throw py::value_error("unsupported Qwen2 CUDA architecture");
        }
        vocab_ = dimension(config, "vocab_size", kMaxVocabulary);
        vocabulary_ = get_permutation(vocab_map, vocab_, "Qwen2 CUDA vocabulary map");
        hidden_ = dimension(config, "hidden_size", kMaxWidth);
        intermediate_ = dimension(config, "intermediate_size", kMaxWidth);
        heads_ = dimension(config, "num_attention_heads", kMaxHeads);
        kv_heads_ = dimension(config, "num_key_value_heads", kMaxHeads);
        positions_ = dimension(config, "max_position_embeddings", kMaxPositions);
        if (hidden_ % heads_ || (hidden_ / heads_) % 2 || heads_ % kv_heads_) {
            throw py::value_error("invalid Qwen2 CUDA grouped attention geometry");
        }
        head_dim_ = hidden_ / heads_;
        if (head_dim_ > kMaxHeadWidth) throw py::value_error("Qwen2 CUDA head width exceeds the supported range");
        kv_width_ = kv_heads_ * head_dim_;
        const float theta = positive(config, "rope_theta");
        eps_ = positive(config, "rms_norm_eps");
        std::vector<float> inverse_frequency(static_cast<std::size_t>(head_dim_ / 2));
        for (std::size_t j = 0; j < inverse_frequency.size(); ++j) {
            const auto exponent = static_cast<float>(j) / static_cast<float>(inverse_frequency.size());
            const float frequency = 1.0F / std::pow(theta, exponent);
            if (!std::isfinite(frequency) || !std::isfinite(frequency * static_cast<float>(positions_ - 1))) {
                throw py::value_error("Qwen2 rotary phase exceeds the supported float32 range");
            }
            inverse_frequency[j] = frequency;
        }

        const auto raw_layers = config["layers"];
        if (!PyList_CheckExact(raw_layers.ptr())) throw py::type_error("Qwen2 layers must be a list");
        const auto layer_configs = py::reinterpret_borrow<py::list>(raw_layers);
        if (layer_configs.empty() || layer_configs.size() > kMaxLayers) {
            throw py::value_error("Qwen2 CUDA layer count is out of range");
        }
        int device_count = 0;
        check_cuda(cudaGetDeviceCount(&device_count), "query Qwen2 CUDA devices");
        if (device_ >= device_count) throw std::runtime_error("requested Qwen2 CUDA device is unavailable");
        const DeviceScope select(device_);
        commands_ = std::make_unique<Commands>(device_);
        inverse_frequency_.upload(inverse_frequency.data(), inverse_frequency.size() * sizeof(float),
                                  commands_->stream(),
                                  "upload Qwen2 rotary frequencies");
        if (!vocabulary_.empty()) {
            logical_vocabulary_.upload(vocabulary_.inverse.data(),
                                       checked_product(vocabulary_.inverse.size(), sizeof(int)),
                                       commands_->stream(), "upload Qwen2 logical vocabulary labels");
        }

        embedding_ = &tensor(tensors, slot(config["embedding_slot"]), {vocab_, hidden_});
        norm_ = &tensor(tensors, slot(config["norm_slot"]), {hidden_});
        head_ = projection(tensors, bases, slot(config["lm_head_slot"]), py::none(), hidden_, vocab_);
        layers_.reserve(layer_configs.size());
        for (const auto raw : layer_configs) {
            const auto layer = require_dict(raw, "Qwen2 layer");
            const auto project = [&](const char* name, int input, int output) {
                const auto p = require_dict(layer[name], name);
                return projection(tensors, bases, slot(p["weight_slot"]), p["bias_slot"], input, output);
            };
            layers_.push_back(Layer{
                &tensor(tensors, slot(layer["input_norm"]), {hidden_}),
                &tensor(tensors, slot(layer["post_attention_norm"]), {hidden_}),
                project("q_proj", hidden_, hidden_), project("k_proj", hidden_, kv_width_),
                project("v_proj", hidden_, kv_width_), project("o_proj", hidden_, hidden_),
                project("gate_proj", hidden_, intermediate_), project("up_proj", hidden_, intermediate_),
                project("down_proj", intermediate_, hidden_),
            });
        }
    }

    py::array_t<float> forward(const py::array& input, py::handle prefill_order) {
        const auto ids = input_tokens(input);
        const auto rows = static_cast<int>(ids.size());
        const auto order = get_permutation(prefill_order, rows, "Qwen2 CUDA prefill order");
        const auto count = checked_product(rows, vocab_);
        if (count > kMaxLogits) throw py::value_error("Qwen2 forward would allocate too many logit elements");
        const auto mapped = physical_prompt(ids, order);
        const auto* host_input = mapped.empty() ? ids.data() : mapped.data();
        py::array_t<float> output({static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(vocab_)});
        auto* host_logits = output.mutable_data();
        {
            py::gil_scoped_release release;
            const std::lock_guard lock(mutex_);
            const DeviceScope select(device_);
            Workspace w(device_, rows, rows, rows, hidden_, kv_width_, layers_.size(), intermediate_, vocab_,
                        false, uses_half_, !bases_.empty());
            const auto stream = commands_->stream();
            w.upload_order(order, stream);
            check_cuda(cudaMemcpyAsync(w.ids, host_input, ids.size() * sizeof(std::int64_t),
                                       cudaMemcpyHostToDevice, stream), "upload Qwen2 input IDs");
            step(w, w.ids, rows, 0, false, 0);
            check_cuda(cudaMemcpyAsync(host_logits, w.logits, count * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream), "download Qwen2 forward logits");
            commands_->wait();
            if (!std::all_of(host_logits, host_logits + count, [](float x) { return std::isfinite(x); })) {
                throw std::invalid_argument("Qwen2 forward produced non-finite logits");
            }
            restore_logits(host_logits, rows, order);
        }
        return output;
    }

    py::array_t<std::int64_t> generate(const py::array& input, py::handle budget_arg, const py::tuple& eos_ids,
                                      py::handle prefill_order) {
        return generate_impl(input, budget_arg, eos_ids, prefill_order, nullptr);
    }

    py::tuple generate_profiled(const py::array& input, py::handle budget_arg, const py::tuple& eos_ids,
                                py::handle prefill_order) {
        GenerationTiming timing;
        auto ids = generate_impl<true>(input, budget_arg, eos_ids, prefill_order, &timing);
        return py::make_tuple(std::move(ids), timing.report());
    }

private:
    template <bool Profile = false>
    py::array_t<std::int64_t> generate_impl(const py::array& input, py::handle budget_arg,
                                           const py::tuple& eos_ids, py::handle prefill_order,
                                           GenerationTiming* timing) {
        if constexpr (Profile) timing->start = GenerationTiming::Clock::now();
        auto ids = input_tokens(input);
        const auto rows = static_cast<int>(ids.size());
        const auto order = get_permutation(prefill_order, rows, "Qwen2 CUDA prefill order");
        const auto budget = static_cast<int>(integer(budget_arg, "max_new_tokens", 0, positions_ - rows));
        std::vector<std::int64_t> eos;
        eos.reserve(eos_ids.size());
        for (const auto id : eos_ids) eos.push_back(integer(id, "eos token", 0, vocab_ - 1));
        std::sort(eos.begin(), eos.end());

        if (budget != 0) {
            const auto mapped = physical_prompt(ids, order);
            const int last_prompt_row = order.empty() ? rows - 1 : order.inverse.back();
            py::gil_scoped_release release;
            const std::lock_guard lock(mutex_);
            const DeviceScope select(device_);
            const int token_count = rows + budget;
            ids.resize(static_cast<std::size_t>(token_count));
            Workspace w(device_, rows, token_count, token_count - 1, hidden_, kv_width_, layers_.size(),
                        intermediate_, vocab_, true, uses_half_, !bases_.empty());
            const auto stream = commands_->stream();
            w.upload_order(order, stream);
            if (!vocabulary_.empty()) w.logical_token.allocate(sizeof(std::int64_t), "allocate Qwen2 selected logical ID");
            const auto* host_input = mapped.empty() ? ids.data() : mapped.data();
            if constexpr (Profile) timing->prefill_start = GenerationTiming::Clock::now();
            // Prompt upload is part of the observed prefill on CUDA. Token
            // boundaries below use the existing waits, never an added fence.
            check_cuda(cudaMemcpyAsync(w.ids, host_input, static_cast<std::size_t>(rows) * sizeof(std::int64_t),
                                       cudaMemcpyHostToDevice, stream), "upload Qwen2 prompt IDs");

            int used = rows;
            for (int i = 0; i < budget; ++i) {
                if (i == 0) {
                    step(w, w.ids, rows, 0, true, last_prompt_row);
                } else {
                    step(w, w.ids + used - 1, 1, used - 1, true, 0);
                }
                const auto* logical = w.ids + used;
                if (vocabulary_.empty()) {
                    kernels::argmax(w.logits, vocab_, w.ids + used, stream);
                } else {
                    kernels::mapped_argmax(w.logits, vocab_, logical_vocabulary_.get<int>(),
                                           w.logical_token.get<std::int64_t>(), w.ids + used, stream);
                    logical = w.logical_token.get<std::int64_t>();
                }
                // Only the selected logical token crosses to the host for the
                // public result and EOS. The next embedding uses its device row.
                auto* chosen = ids.data() + used;
                check_cuda(cudaMemcpyAsync(chosen, logical, sizeof(std::int64_t),
                                           cudaMemcpyDeviceToHost, stream), "download Qwen2 selected token");
                commands_->wait();
                if (*chosen < 0 || *chosen >= vocab_) {
                    throw std::invalid_argument("Qwen2 generation produced non-finite logits");
                }
                ++used;
                const bool ended = std::binary_search(eos.begin(), eos.end(), *chosen);
                if constexpr (Profile) {
                    if (i == 0 || ended || i + 1 == budget) {
                        const auto selected = GenerationTiming::Clock::now();
                        if (i == 0) timing->first_token = selected;
                        if (ended || i + 1 == budget) timing->last_token = selected;
                    }
                }
                if (ended) break;
            }
            ids.resize(static_cast<std::size_t>(used));
        }

        py::array_t<std::int64_t> output({py::ssize_t{1}, static_cast<py::ssize_t>(ids.size())});
        std::memcpy(output.mutable_data(), ids.data(), ids.size() * sizeof(std::int64_t));
        if constexpr (Profile) timing->end = GenerationTiming::Clock::now();
        return output;
    }

    std::vector<std::int64_t> physical_prompt(const std::vector<std::int64_t>& input,
                                               const Permutation& order) const {
        if (order.empty() && vocabulary_.empty()) return {};
        std::vector<std::int64_t> output(input.size());
        for (std::size_t physical = 0; physical < input.size(); ++physical) {
            const auto id = input[order.empty() ? physical : static_cast<std::size_t>(order.forward[physical])];
            output[physical] = vocabulary_.empty() ? id : vocabulary_.forward[id];
        }
        return output;
    }

    void restore_logits(float* logits, int rows, const Permutation& order) const {
        if (order.empty() && vocabulary_.empty()) return;
        // This is the public forward() host boundary. Only one extra vocabulary
        // row is needed, even for the maximum permitted logit matrix.
        std::vector<float> scratch(static_cast<std::size_t>(vocab_));
        const auto row = [&](int i) { return logits + static_cast<std::size_t>(i) * vocab_; };
        if (!order.empty()) {
            std::vector<bool> visited(static_cast<std::size_t>(rows));
            for (int i = 0; i < rows; ++i) {
                if (visited[i] || order.forward[i] == i) continue;
                auto source = i;
                std::copy_n(row(i), vocab_, scratch.begin());
                do {
                    const auto destination = order.forward[source];
                    std::swap_ranges(scratch.begin(), scratch.end(), row(destination));
                    visited[source] = true;
                    source = destination;
                } while (source != i);
            }
        }
        if (!vocabulary_.empty()) {
            for (int r = 0; r < rows; ++r) {
                auto* out = row(r);
                std::copy_n(out, vocab_, scratch.begin());
                for (int v = 0; v < vocab_; ++v) out[v] = scratch[vocabulary_.forward[v]];
            }
        }
    }

    std::vector<std::int64_t> input_tokens(const py::array& input) const {
        if (input.ndim() != 1 || input.shape(0) <= 0 || input.shape(0) > positions_ ||
            !input.dtype().is(py::dtype::of<std::int64_t>()) ||
            (input.flags() & py::array::c_style) == 0 ||
            reinterpret_cast<std::uintptr_t>(input.data()) % alignof(std::int64_t) != 0) {
            throw py::value_error("Qwen2 CUDA input must be nonempty aligned, contiguous, native int64 [tokens]");
        }
        const auto* p = static_cast<const std::int64_t*>(input.data());
        std::vector<std::int64_t> ids(p, p + input.shape(0));
        for (const auto id : ids) {
            if (id < 0 || id >= vocab_) throw py::value_error("Qwen2 input token is outside the vocabulary");
        }
        return ids;
    }

    const Tensor& tensor(const py::dict& tensors, std::int64_t index,
                         std::initializer_list<int> expected_shape) {
        const auto candidate = tensors[py::int_(index)];
        if (!py::isinstance<py::array>(candidate)) throw py::type_error("Qwen2 tensor must be a NumPy ndarray");
        const auto array = py::reinterpret_borrow<py::array>(candidate);
        if (array.ndim() != static_cast<py::ssize_t>(expected_shape.size()) ||
            !std::equal(expected_shape.begin(), expected_shape.end(), array.shape()) ||
            (array.flags() & py::array::c_style) == 0) {
            throw py::value_error("Qwen2 CUDA tensor shape/layout does not match the model");
        }
        bool fp16;
        if (array.dtype().is(py::dtype::of<float>())) {
            fp16 = false;
        } else if (array.dtype().is(py::dtype("float16"))) {
            fp16 = true;
        } else {
            throw py::type_error("Qwen2 CUDA tensor must have native float32 or float16 dtype");
        }
        if (reinterpret_cast<std::uintptr_t>(array.data()) % (fp16 ? alignof(__half) : alignof(float)) != 0) {
            throw py::value_error("Qwen2 CUDA tensor storage is unaligned");
        }
        const auto [it, inserted] = tensors_.try_emplace(index, device_);
        if (inserted) {
            auto& target = it->second;
            target.fp16 = fp16;
            const auto n = static_cast<std::size_t>(array.size());
            const auto bytes = checked_product(n, fp16 ? sizeof(__half) : sizeof(float));
            const void* data = array.data();
            {
                py::gil_scoped_release release;
                require_finite_weights(data, fp16, n);
                target.data.upload(data, bytes, commands_->stream(), "upload resident Qwen2 CUDA tensor");
            }
        }
        return it->second;
    }

    Projection projection(const py::dict& tensors, const py::dict& bases, std::int64_t index,
                          py::handle bias_slot, int input, int output) {
        Projection p{&tensor(tensors, index, {output, input}), nullptr, nullptr, input, output};
        uses_half_ = uses_half_ || p.weight->fp16;
        if (!bias_slot.is_none()) p.bias = &tensor(tensors, slot(bias_slot), {output});
        const auto key = py::int_(index);
        if (bases.contains(key)) {
            const auto basis = py::reinterpret_borrow<py::object>(bases[key]);
            const auto view = input_basis_view(basis);
            if (view.permutation.size() != static_cast<std::size_t>(input) ||
                view.rotations.size() != static_cast<std::size_t>(input / 2)) {
                throw py::value_error("Qwen2 CUDA input basis width does not match projection");
            }
            const auto [it, inserted] = bases_.try_emplace(index, device_);
            if (inserted) {
                // Transport only the coordinates of the existing bound
                // input operator. No key or derivation runs on this path.
                std::vector<std::uint32_t> perm(view.permutation.begin(), view.permutation.end());
                it->second.permutation.upload(perm.data(), perm.size() * sizeof(perm[0]),
                                              commands_->stream(),
                                              "upload existing Qwen2 input permutation");
                it->second.rotations.upload(view.rotations.data(), view.rotations.size_bytes(),
                                            commands_->stream(),
                                            "upload existing Qwen2 input rotations");
            }
            p.basis = &it->second;
        }
        return p;
    }

    void linear(const float* x, const Projection& p, int rows, float* output, Workspace& w) const {
        const auto stream = commands_->stream();
        const auto input_count = static_cast<std::size_t>(rows) * p.input;
        if (p.basis) {
            const auto work = static_cast<std::size_t>(rows) * ((p.input + 1) / 2);
            const auto blocks = static_cast<unsigned>(std::min<std::size_t>(4096, (work - 1) / 256 + 1));
            apply_existing_basis<<<blocks, 256, 0, stream>>>(
                x, w.rotated, p.basis->permutation.get<std::uint32_t>(),
                p.basis->rotations.get<NativeBasisRotation>(), work, p.input);
            check_cuda(cudaGetLastError(), "launch existing Qwen2 input basis");
            x = w.rotated;
        }
        const bool fp16 = p.weight->fp16;
        const void* matrix_x = x;
        if (fp16) {
            matrix_x = w.half_buffer.get<__half>();
            kernels::narrow(x, w.half_buffer.get<__half>(), input_count, stream);
        }

        const auto dtype = fp16 ? CUDA_R_16F : CUDA_R_32F;
        const auto compute = fp16 ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_PEDANTIC;
        const float alpha = 1.0F;
        const float beta = 0.0F;
        // Row-major x @ weight.T as column-major weight.T @ x.
        check_blas(cublasGemmEx(commands_->blas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                p.output, rows, p.input, &alpha,
                                p.weight->data.get(), dtype, p.input, matrix_x, dtype, p.input,
                                &beta, output, CUDA_R_32F, p.output, compute, CUBLAS_GEMM_DEFAULT),
                   "execute Qwen2 projection");
        if (p.bias) {
            kernels::bias(output, p.bias->data.get(), p.bias->fp16,
                          static_cast<std::size_t>(rows) * p.output, p.output, stream);
        }
    }

    void rmsnorm(const float* input, const Tensor& weight, float* output, int rows) const {
        kernels::rmsnorm(input, weight.data.get(), weight.fp16, output, rows, hidden_, eps_, commands_->stream());
    }

    void step(Workspace& w, const std::int64_t* input, int rows, int start, bool last_only,
              int last_prompt_row) const {
        const auto stream = commands_->stream();
        const auto state_elements = static_cast<std::size_t>(rows) * hidden_;
        const auto mlp_elements = static_cast<std::size_t>(rows) * intermediate_;
        const auto* positions = start == 0 ? w.row_positions.get<int>() : nullptr;
        kernels::embedding(input, embedding_->data.get(), embedding_->fp16, w.state, rows, hidden_, stream);
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            const auto& layer = layers_[i];
            rmsnorm(w.state, *layer.input_norm, w.normalized, rows);
            linear(w.normalized, layer.q, rows, w.q, w);
            linear(w.normalized, layer.k, rows, w.k, w);
            linear(w.normalized, layer.v, rows, w.v, w);
            kernels::rope(w.q, w.k, rows, heads_, kv_heads_, head_dim_, start,
                          inverse_frequency_.get<float>(), stream, positions);
            kernels::attention(w.q, w.k, w.v, w.keys + i * w.kv_layer_stride,
                               w.values + i * w.kv_layer_stride, w.mixed,
                               rows, heads_, kv_heads_, head_dim_, start, stream,
                               positions, w.key_rows.get<int>(), w.prefill_rows);
            linear(w.mixed, layer.o, rows, w.update, w);
            kernels::residual(w.state, w.update, state_elements, stream);
            rmsnorm(w.state, *layer.post_norm, w.normalized, rows);
            linear(w.normalized, layer.gate, rows, w.gate, w);
            linear(w.normalized, layer.up, rows, w.up, w);
            kernels::swiglu(w.gate, w.up, mlp_elements, stream);
            linear(w.gate, layer.down, rows, w.update, w);
            kernels::residual(w.state, w.update, state_elements, stream);
        }
        const float* final = last_only ? w.state + static_cast<std::size_t>(last_prompt_row) * hidden_ : w.state;
        const int output_rows = last_only ? 1 : rows;
        rmsnorm(final, *norm_, w.normalized, output_rows);
        linear(w.normalized, head_, output_rows, w.logits, w);
    }

    const int device_;
    int vocab_ = 0, hidden_ = 0, intermediate_ = 0, heads_ = 0, kv_heads_ = 0;
    int head_dim_ = 0, kv_width_ = 0, positions_ = 0;
    float eps_ = 0.0F;
    bool uses_half_ = false;
    Allocation inverse_frequency_;
    Allocation logical_vocabulary_;
    Permutation vocabulary_;
    std::unique_ptr<Commands> commands_;
    std::map<std::int64_t, Tensor> tensors_;
    std::map<std::int64_t, ProjectionBasis> bases_;
    const Tensor* embedding_ = nullptr;
    const Tensor* norm_ = nullptr;
    Projection head_;
    std::vector<Layer> layers_;
    std::mutex mutex_;
};

} // namespace

void bind_cuda_qwen2(py::module_& module) {
    module.def("cuda_memory_info", [](py::handle index) {
        const auto device = static_cast<int>(integer(
            index, "CUDA device index", 0, std::numeric_limits<int>::max()));
        std::size_t free = 0, total = 0;
        {
            py::gil_scoped_release release;
            const DeviceScope select(device);
            check_cuda(cudaMemGetInfo(&free, &total), "sample CUDA device memory");
        }
        return py::make_tuple(free, total);
    }, py::arg("device_index"), "Return the CUDA-visible device's free and total bytes, not process usage.");
    py::class_<CudaQwen2>(module, "CudaQwen2",
                         "Device-resident Qwen2 inference with FP16/FP32 weights and FP32 KV caches.")
        .def(py::init<const py::dict&, const py::dict&, int, const py::dict&, py::handle>(),
             py::arg("config").noconvert(), py::arg("tensors").noconvert(), py::arg("device") = 0,
             py::arg("bases").noconvert() = py::dict(), py::arg("vocab_map") = py::none())
        .def("forward", &CudaQwen2::forward, py::arg("input_ids").noconvert(), py::arg("prefill_order") = py::none())
        .def("generate", &CudaQwen2::generate, py::arg("input_ids").noconvert(),
             py::arg("max_new_tokens"), py::arg("eos_token_ids").noconvert(), py::arg("prefill_order") = py::none())
        .def("generate_profiled", &CudaQwen2::generate_profiled, py::arg("input_ids").noconvert(),
             py::arg("max_new_tokens"), py::arg("eos_token_ids").noconvert(), py::arg("prefill_order") = py::none(),
             "Return IDs and host-observed first and last token selection timings.");
}

} // namespace shieldtorch
