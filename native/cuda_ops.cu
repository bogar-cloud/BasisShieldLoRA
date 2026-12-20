#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace shieldtorch {
namespace {

constexpr unsigned kThreads = 256;
constexpr unsigned kMaxBlocks = 4096;

[[noreturn]] void cuda_failure(cudaError_t status, const char* operation) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        cuda_failure(status, operation);
    }
}

const char* cublas_status_name(cublasStatus_t status) noexcept {
    switch (status) {
    case CUBLAS_STATUS_NOT_INITIALIZED: return "not initialized";
    case CUBLAS_STATUS_ALLOC_FAILED: return "allocation failed";
    case CUBLAS_STATUS_INVALID_VALUE: return "invalid value";
    case CUBLAS_STATUS_ARCH_MISMATCH: return "architecture mismatch";
    case CUBLAS_STATUS_MAPPING_ERROR: return "mapping error";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "execution failed";
    case CUBLAS_STATUS_INTERNAL_ERROR: return "internal error";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "not supported";
    default: return "unknown status";
    }
}

void check_cublas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": " + cublas_status_name(status) +
                                 " (" + std::to_string(static_cast<int>(status)) + ")");
    }
}

bool cuda_available(int device) noexcept {
    if (device < 0) {
        return false;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return device < count;
}

void check_device(int device) {
    if (device < 0) {
        throw py::value_error("CUDA device index must be nonnegative");
    }
    int count = 0;
    check_cuda(cudaGetDeviceCount(&count), "query CUDA devices");
    if (device >= count) {
        throw std::runtime_error("requested CUDA device " + std::to_string(device) +
                                 " is unavailable (visible devices: " + std::to_string(count) +
                                 "); no CPU fallback is used");
    }
}

class DeviceGuard {
public:
    explicit DeviceGuard(int device) {
        check_cuda(cudaGetDevice(&previous_), "query current CUDA device");
        if (previous_ != device) {
            check_cuda(cudaSetDevice(device), "select CUDA device");
            switched_ = true;
        }
    }

    ~DeviceGuard() {
        if (switched_) {
            (void)cudaSetDevice(previous_);
        }
    }

    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

private:
    int previous_{};
    bool switched_{false};
};

// Deletion must be noexcept: Python can discard an instance on a different
// host thread/device, including during interpreter or CUDA shutdown.
class CleanupDeviceGuard {
public:
    explicit CleanupDeviceGuard(int device) noexcept {
        if (cudaGetDevice(&previous_) != cudaSuccess) {
            return;
        }
        if (previous_ == device) {
            selected_ = true;
            return;
        }
        switched_ = cudaSetDevice(device) == cudaSuccess;
        selected_ = switched_;
    }

    ~CleanupDeviceGuard() {
        if (switched_) {
            (void)cudaSetDevice(previous_);
        }
    }

    explicit operator bool() const noexcept { return selected_; }

    CleanupDeviceGuard(const CleanupDeviceGuard&) = delete;
    CleanupDeviceGuard& operator=(const CleanupDeviceGuard&) = delete;

private:
    int previous_{};
    bool switched_{false};
    bool selected_{false};
};

class DeviceBuffer {
public:
    explicit DeviceBuffer(int device) noexcept : device_(device) {}
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    ~DeviceBuffer() {
        if (pointer_ != nullptr) {
            const CleanupDeviceGuard guard(device_);
            if (guard) {
                (void)cudaFree(pointer_);
            }
        }
    }

    // The calling scope holds a device guard. Allocations are retained and
    // reused across calls; the model does not re-upload weights on each token.
    void ensure(std::size_t bytes) {
        if (bytes <= capacity_) {
            return;
        }
        if (pointer_ != nullptr) {
            check_cuda(cudaFree(pointer_), "free old CUDA workspace");
            pointer_ = nullptr;
            capacity_ = 0;
        }
        void* replacement = nullptr;
        check_cuda(cudaMalloc(&replacement, bytes), "allocate CUDA buffer");
        pointer_ = replacement;
        capacity_ = bytes;
    }

    void upload(const void* source, std::size_t bytes) {
        ensure(bytes);
        check_cuda(cudaMemcpy(pointer_, source, bytes, cudaMemcpyHostToDevice), "copy input to CUDA");
    }

    void download(void* target, std::size_t bytes) const {
        check_cuda(cudaMemcpy(target, pointer_, bytes, cudaMemcpyDeviceToHost), "copy result from CUDA");
    }

    void* data() noexcept { return pointer_; }
    const void* data() const noexcept { return pointer_; }

private:
    int device_;
    void* pointer_{nullptr};
    std::size_t capacity_{0};
};

class BlasContext {
public:
    explicit BlasContext(int device) : device_(device) {
        const DeviceGuard guard(device_);
        check_cublas(cublasCreate(&handle_), "create cuBLAS handle");
        try {
            check_cublas(cublasSetPointerMode(handle_, CUBLAS_POINTER_MODE_HOST),
                         "set cuBLAS scalar mode");
            check_cublas(cublasSetMathMode(handle_, CUBLAS_DEFAULT_MATH), "set cuBLAS math mode");
            check_cublas(cublasSetAtomicsMode(handle_, CUBLAS_ATOMICS_NOT_ALLOWED),
                         "set cuBLAS atomics mode");
        } catch (...) {
            (void)cublasDestroy(handle_);
            throw;
        }
    }

    ~BlasContext() {
        const CleanupDeviceGuard guard(device_);
        if (guard) {
            (void)cublasDestroy(handle_);
        }
    }

    cublasHandle_t handle() const noexcept { return handle_; }
    std::mutex mutex;

private:
    int device_;
    cublasHandle_t handle_{};
};

std::shared_ptr<BlasContext> device_blas(int device) {
    // All persistent projections on a device can use the same handle. In
    // particular, 196 Qwen projections do not create 196 cuBLAS workspaces.
    static std::mutex mutex;
    static std::map<int, std::weak_ptr<BlasContext>> contexts;
    const std::lock_guard lock(mutex);
    auto& weak = contexts[device];
    if (auto existing = weak.lock()) {
        return existing;
    }
    auto created = std::make_shared<BlasContext>(device);
    weak = created;
    return created;
}

enum class Precision { f16, f32 };

struct ArrayView {
    const void* data;
    std::size_t count;
    Precision precision;
};

static_assert(sizeof(__half) == sizeof(std::uint16_t));
static_assert(std::endian::native == std::endian::little, "CUDA NumPy storage requires a little-endian host");

std::size_t value_bytes(Precision precision) noexcept {
    return precision == Precision::f16 ? sizeof(__half) : sizeof(float);
}

ArrayView storage_view(const py::array& array, const char* name, bool permit_half) {
    const auto dtype = array.dtype();
    Precision precision;
    if (dtype.is(py::dtype::of<float>())) {
        precision = Precision::f32;
    } else if (permit_half && dtype.is(py::dtype("float16"))) {
        precision = Precision::f16;
    } else {
        throw py::type_error(std::string(name) +
                             (permit_half ? " must have native-endian float16 or float32 dtype"
                                          : " must have native-endian float32 dtype"));
    }
    if ((array.flags() & py::array::c_style) == 0) {
        throw py::value_error(std::string(name) + " must be C-contiguous");
    }
    const auto count = static_cast<std::size_t>(array.size());
    const auto* data = array.data();
    const auto alignment = precision == Precision::f16 ? alignof(__half) : alignof(float);
    if (count != 0 && reinterpret_cast<std::uintptr_t>(data) % alignment != 0) {
        throw py::value_error(std::string(name) + " must be aligned for its dtype");
    }
    return {data, count, precision};
}

void check_finite(const ArrayView& view, const char* name, bool narrow_half = false) {
    if (view.precision == Precision::f16) {
        // Inspect the binary16 representation, without type-punning NumPy's
        // float16 buffers or relying on a host-side CUDA conversion intrinsic.
        const auto* bytes = static_cast<const unsigned char*>(view.data);
        for (std::size_t i = 0; i < view.count; ++i) {
            const auto upper = bytes[2 * i + 1];  // CUDA host arrays are little-endian.
            if ((upper & 0x7cU) == 0x7cU) {
                throw std::invalid_argument(std::string(name) + " must contain only finite values");
            }
        }
        return;
    }
    const auto* values = static_cast<const float*>(view.data);
    for (std::size_t i = 0; i < view.count; ++i) {
        if (!std::isfinite(values[i])) {
            throw std::invalid_argument(std::string(name) + " must contain only finite values");
        }
        if (narrow_half && std::abs(values[i]) > 65504.0F) {
            throw std::invalid_argument(std::string(name) + " exceeds the finite float16 range");
        }
    }
}

int dimension(py::ssize_t value, const char* name) {
    if (value < 1 || value > std::numeric_limits<int>::max()) {
        throw py::value_error(std::string(name) + " must be positive and fit the native CUDA int range");
    }
    return static_cast<int>(value);
}

int rows_for(const py::array& x, int width) {
    if (x.ndim() < 1 || x.shape(x.ndim() - 1) != width) {
        throw py::value_error("the final x axis must match the input width");
    }
    const auto rows = x.size() / width;
    if (rows > std::numeric_limits<int>::max()) {
        throw py::value_error("number of rows exceeds the native CUDA int range");
    }
    return static_cast<int>(rows);
}

std::size_t element_count(int rows, int width) {
    constexpr auto max_elements =
        static_cast<std::size_t>(std::numeric_limits<py::ssize_t>::max()) / sizeof(float);
    const auto r = static_cast<std::size_t>(rows);
    const auto w = static_cast<std::size_t>(width);
    if (r > max_elements / w) {
        throw py::value_error("CUDA array extent exceeds the supported allocation range");
    }
    return r * w;
}

std::vector<py::ssize_t> result_shape(const py::array& x, int width) {
    std::vector<py::ssize_t> shape(x.shape(), x.shape() + x.ndim());
    shape.back() = static_cast<py::ssize_t>(width);
    return shape;
}

unsigned work_blocks(std::size_t count) {
    // count is a positive, already-bounded native array size.
    return static_cast<unsigned>(std::min<std::size_t>((count - 1) / kThreads + 1, kMaxBlocks));
}

__global__ void narrow_to_half(const float* in, __half* out, std::size_t n) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        out[i] = __float2half_rn(in[i]);
    }
}

__device__ float as_float(float value) { return value; }
__device__ float as_float(__half value) { return __half2float(value); }

template <class Weight>
__global__ void add_bias(float* output, const Weight* bias, std::size_t n, unsigned width) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        output[i] += as_float(bias[i % width]);
    }
}

template <class Weight>
__global__ void rmsnorm_rows(const float* x, const Weight* weight, float* output,
                             int rows, int width, float sqrt_eps) {
    __shared__ float scratch[kThreads];
    const unsigned tid = threadIdx.x;
    for (std::size_t row = blockIdx.x; row < static_cast<std::size_t>(rows); row += gridDim.x) {
        const auto row_start = row * static_cast<std::size_t>(width);
        float max_abs = 0.0F;
        for (unsigned j = tid; j < static_cast<unsigned>(width); j += blockDim.x) {
            max_abs = fmaxf(max_abs, fabsf(x[row_start + j]));
        }
        scratch[tid] = max_abs;
        __syncthreads();
        for (unsigned stride = kThreads / 2; stride != 0; stride /= 2) {
            if (tid < stride) {
                scratch[tid] = fmaxf(scratch[tid], scratch[tid + stride]);
            }
            __syncthreads();
        }
        // Rescale before accumulating squares, retaining FP32 accumulation
        // without overflowing for large finite FP32 inputs.
        const float row_scale = fmaxf(scratch[0], sqrt_eps);
        __syncthreads();
        float sum = 0.0F;
        for (unsigned j = tid; j < static_cast<unsigned>(width); j += blockDim.x) {
            const float scaled = x[row_start + j] / row_scale;
            sum = fmaf(scaled, scaled, sum);
        }
        scratch[tid] = sum;
        __syncthreads();
        for (unsigned stride = kThreads / 2; stride != 0; stride /= 2) {
            if (tid < stride) {
                scratch[tid] += scratch[tid + stride];
            }
            __syncthreads();
        }
        const float scaled_eps = sqrt_eps / row_scale;
        const float inverse_rms = rsqrtf(scratch[0] / static_cast<float>(width) +
                                        scaled_eps * scaled_eps);
        for (unsigned j = tid; j < static_cast<unsigned>(width); j += blockDim.x) {
            output[row_start + j] =
                (x[row_start + j] / row_scale) * inverse_rms * as_float(weight[j]);
        }
        __syncthreads();
    }
}

class CudaLinear {
public:
    CudaLinear(const py::array& weight, const py::object& bias, int device)
        : device_(device), weight_(device), bias_(device), input_(device),
          half_input_(device), output_(device) {
        if (weight.ndim() != 2) {
            throw py::value_error("weight must have shape [out, in]");
        }
        out_width_ = dimension(weight.shape(0), "output width");
        in_width_ = dimension(weight.shape(1), "input width");
        const auto w = storage_view(weight, "weight", true);
        weight_precision_ = w.precision;
        const bool has_bias = !bias.is_none();
        ArrayView b{};
        if (has_bias) {
            if (!py::isinstance<py::array>(bias)) {
                throw py::type_error("bias must be a NumPy ndarray or None");
            }
            const auto array = py::reinterpret_borrow<py::array>(bias);
            if (array.ndim() != 1 || array.shape(0) != out_width_) {
                throw py::value_error("bias must have shape [out]");
            }
            b = storage_view(array, "bias", true);
            bias_precision_ = b.precision;
        }
        (void)element_count(out_width_, in_width_);
        check_device(device_);
        {
            py::gil_scoped_release release;
            check_finite(w, "weight");
            if (has_bias) {
                check_finite(b, "bias");
            }
            const DeviceGuard guard(device_);
            weight_.upload(w.data, w.count * value_bytes(w.precision));
            if (has_bias) {
                bias_.upload(b.data, b.count * value_bytes(b.precision));
            }
            blas_ = device_blas(device_);
        }
    }

    py::array_t<float> call(const py::array& x) {
        const int rows = rows_for(x, in_width_);
        const auto in = storage_view(x, "x", false);
        const auto output_elements = element_count(rows, out_width_);
        py::array_t<float> result(result_shape(x, out_width_));
        if (rows == 0) {
            return result;
        }
        auto* output = result.mutable_data();
        {
            py::gil_scoped_release release;
            const std::lock_guard instance_lock(mutex_);
            const bool fp16 = weight_precision_ == Precision::f16;
            check_finite(in, "x", fp16);
            const DeviceGuard guard(device_);
            // The context uses the default stream, and the final D2H copy
            // waits for all work for this invocation before releasing the lock.
            const std::lock_guard context_lock(blas_->mutex);
            input_.upload(in.data, in.count * sizeof(float));
            output_.ensure(output_elements * sizeof(float));

            const void* matrix_x = input_.data();
            if (fp16) {
                half_input_.ensure(in.count * sizeof(__half));
                narrow_to_half<<<work_blocks(in.count), kThreads>>>(
                    static_cast<const float*>(input_.data()), static_cast<__half*>(half_input_.data()),
                    in.count);
                check_cuda(cudaGetLastError(), "convert CUDA activations to FP16");
                matrix_x = half_input_.data();
            }
            const auto dtype = fp16 ? CUDA_R_16F : CUDA_R_32F;
            const auto compute = fp16 ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_PEDANTIC;
            const float alpha = 1.0F;
            const float beta = 0.0F;
            // Row-major x @ w.T is column-major w.T @ x with dimensions
            // (out, rows, in). Output is row-major [rows, out] on the host.
            check_cublas(cublasGemmEx(blas_->handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                                     out_width_, rows, in_width_, &alpha,
                                     weight_.data(), dtype, in_width_,
                                     matrix_x, dtype, in_width_, &beta,
                                     output_.data(), CUDA_R_32F, out_width_,
                                     compute, CUBLAS_GEMM_DEFAULT),
                         "cuBLAS fused_shield_linear GEMM");
            if (bias_.data() != nullptr) {
                if (bias_precision_ == Precision::f16) {
                    add_bias<<<work_blocks(output_elements), kThreads>>>(
                        static_cast<float*>(output_.data()), static_cast<const __half*>(bias_.data()),
                        output_elements, static_cast<unsigned>(out_width_));
                } else {
                    add_bias<<<work_blocks(output_elements), kThreads>>>(
                        static_cast<float*>(output_.data()), static_cast<const float*>(bias_.data()),
                        output_elements, static_cast<unsigned>(out_width_));
                }
                check_cuda(cudaGetLastError(), "add CUDA linear bias");
            }
            output_.download(output, output_elements * sizeof(float));
        }
        return result;
    }

private:
    int device_;
    int in_width_{};
    int out_width_{};
    Precision weight_precision_{Precision::f32};
    Precision bias_precision_{Precision::f32};
    DeviceBuffer weight_;
    DeviceBuffer bias_;
    DeviceBuffer input_;
    DeviceBuffer half_input_;
    DeviceBuffer output_;
    std::shared_ptr<BlasContext> blas_;
    std::mutex mutex_;
};

class CudaRMSNorm {
public:
    CudaRMSNorm(const py::array& weight, double eps, int device)
        : device_(device), weight_(device), input_(device), output_(device) {
        if (!std::isfinite(eps) || eps <= 0.0) {
            throw py::value_error("eps must be finite and positive");
        }
        const float fp32_eps = static_cast<float>(eps);
        if (!std::isfinite(fp32_eps) || fp32_eps <= 0.0F) {
            throw py::value_error("eps must be representable as a positive finite float32");
        }
        sqrt_eps_ = std::sqrt(fp32_eps);
        if (weight.ndim() != 1) {
            throw py::value_error("weight must have shape [hidden]");
        }
        width_ = dimension(weight.shape(0), "hidden width");
        const auto w = storage_view(weight, "weight", true);
        precision_ = w.precision;
        check_device(device_);
        {
            py::gil_scoped_release release;
            check_finite(w, "weight");
            const DeviceGuard guard(device_);
            weight_.upload(w.data, w.count * value_bytes(w.precision));
        }
    }

    py::array_t<float> call(const py::array& x) {
        const int rows = rows_for(x, width_);
        const auto in = storage_view(x, "x", false);
        const auto elements = element_count(rows, width_);
        py::array_t<float> result(result_shape(x, width_));
        if (rows == 0) {
            return result;
        }
        auto* result_data = result.mutable_data();
        {
            py::gil_scoped_release release;
            const std::lock_guard lock(mutex_);
            check_finite(in, "x");
            const DeviceGuard guard(device_);
            const auto bytes = elements * sizeof(float);
            input_.upload(in.data, bytes);
            output_.ensure(bytes);
            const auto grid = std::min(static_cast<unsigned>(rows), kMaxBlocks);
            const auto* source = static_cast<const float*>(input_.data());
            auto* target = static_cast<float*>(output_.data());
            if (precision_ == Precision::f16) {
                rmsnorm_rows<<<grid, kThreads>>>(source, static_cast<const __half*>(weight_.data()),
                                                target, rows, width_, sqrt_eps_);
            } else {
                rmsnorm_rows<<<grid, kThreads>>>(source, static_cast<const float*>(weight_.data()),
                                                target, rows, width_, sqrt_eps_);
            }
            check_cuda(cudaGetLastError(), "launch CUDA RMSNorm");
            output_.download(result_data, bytes);
        }
        return result;
    }

private:
    int device_;
    int width_{};
    float sqrt_eps_{};
    Precision precision_{Precision::f32};
    DeviceBuffer weight_;
    DeviceBuffer input_;
    DeviceBuffer output_;
    std::mutex mutex_;
};

} // namespace

void bind_cuda(py::module_& module) {
    module.def("cuda_available", &cuda_available, py::arg("device") = 0,
               "Return whether the CUDA Runtime can see this device index.");
    py::class_<CudaLinear>(module, "CudaLinear",
                          "CUDA linear with resident FP16/FP32 weights and FP32 GEMM accumulation.")
        .def(py::init<const py::array&, const py::object&, int>(), py::arg("weight").noconvert(),
             py::arg("bias") = py::none(), py::arg("device") = 0)
        .def("__call__", &CudaLinear::call, py::arg("x").noconvert(),
             "Run on CUDA with contiguous host float32 input and return an owned float32 array.");
    py::class_<CudaRMSNorm>(module, "CudaRMSNorm",
                           "CUDA RMSNorm with resident FP16/FP32 weights and FP32 accumulation.")
        .def(py::init<const py::array&, double, int>(), py::arg("weight").noconvert(),
             py::arg("eps") = 1e-5, py::arg("device") = 0)
        .def("__call__", &CudaRMSNorm::call, py::arg("x").noconvert(),
             "Run on CUDA with contiguous host float32 input and return an owned float32 array.");
    module.def("cuda_gemm", [](const py::array& x, const py::array& w, const py::object& bias,
                               int device) { return CudaLinear(w, bias, device).call(x); },
               py::arg("x").noconvert(), py::arg("weight").noconvert(),
               py::arg("bias") = py::none(), py::arg("device") = 0,
               "One-shot CUDA x @ weight.T + bias; prefer CudaLinear for repeated use.");
    module.def("cuda_fused_shield_rmsnorm",
               [](const py::array& x, const py::array& w, double eps, int device) {
                   return CudaRMSNorm(w, eps, device).call(x);
               }, py::arg("x").noconvert(), py::arg("weight").noconvert(),
               py::arg("eps") = 1e-5, py::arg("device") = 0,
               "One-shot CUDA RMSNorm; prefer CudaRMSNorm for repeated use.");
}

} // namespace shieldtorch
