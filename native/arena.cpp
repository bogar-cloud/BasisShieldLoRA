#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "sha256_platform.hpp"

#ifdef _WIN32
#include "windows_file.hpp"
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace py = pybind11;

namespace shieldtorch {
namespace {

static_assert(sizeof(float) == 4);
static_assert(sizeof(std::size_t) >= 8, "ShieldArena requires a 64-bit host");

constexpr std::uint64_t max_file_bytes = UINT64_C(16) << 30;
constexpr std::size_t max_tensors = 16'384;
constexpr std::size_t max_rank = 32;
constexpr std::size_t chunk_bytes = 1U << 20;
using Digest = detail::Sha256Digest;
#ifdef _WIN32
using NativePath = std::wstring;
#else
using NativePath = std::string;
#endif

enum class Dtype { float16, float32 };

constexpr std::uint64_t item_size(Dtype dtype) noexcept {
    return dtype == Dtype::float16 ? sizeof(std::uint16_t) : sizeof(float);
}

py::dtype numpy_dtype(Dtype dtype) {
    return dtype == Dtype::float16 ? py::dtype("float16") : py::dtype::of<float>();
}

struct Entry {
    std::uint64_t offset;
    std::uint64_t bytes;
    std::vector<py::ssize_t> shape;
    Dtype dtype;
};

// Physical file offsets need not be multiples of each slot's alignment: e.g.
// a half scalar can precede a float tensor. Give each slot typed, aligned
// storage while streaming the original file order into the single SHA-256.
using TensorStorage = std::variant<std::vector<std::uint16_t>, std::vector<float>>;

#ifdef _WIN32
using IoError = windows::IoError;

[[noreturn]] void io_to_python(const NativePath& path, IoError error) {
    const auto filename = py::cast(path);
    PyErr_SetExcFromWindowsErrWithFilenameObject(PyExc_OSError, static_cast<int>(error.code), filename.ptr());
    throw py::error_already_set();
}
#else
struct IoError {
    int code;
};

[[noreturn]] void io_error() { throw IoError{errno}; }

[[noreturn]] void io_to_python(const std::string& path, IoError error) {
    errno = error.code;
    PyErr_SetFromErrnoWithFilename(PyExc_OSError, path.c_str());
    throw py::error_already_set();
}

class Fd {
public:
    explicit Fd(int value) : value_(value) { if (value_ < 0) io_error(); }
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    ~Fd() { if (value_ >= 0) (void)::close(value_); }
    [[nodiscard]] int get() const noexcept { return value_; }
    void close_checked() {
        // On Linux close releases the descriptor even on interruption.
        const auto old = std::exchange(value_, -1);
        if (::close(old) < 0) io_error();
    }
private:
    int value_;
};
#endif

void require_little_endian() {
    if constexpr (std::endian::native != std::endian::little) {
        throw std::runtime_error("ShieldArena requires a little-endian host");
    }
}

NativePath fs_path(const py::handle path) {
    auto value = py::reinterpret_steal<py::object>(PyOS_FSPath(path.ptr()));
    if (!value) throw py::error_already_set();
#ifdef _WIN32
    if (PyBytes_Check(value.ptr())) {
        value = py::reinterpret_steal<py::object>(
            PyUnicode_DecodeFSDefaultAndSize(PyBytes_AS_STRING(value.ptr()), PyBytes_GET_SIZE(value.ptr())));
        if (!value) throw py::error_already_set();
    }
#else
    if (PyUnicode_Check(value.ptr())) {
        value = py::reinterpret_steal<py::object>(PyUnicode_EncodeFSDefault(value.ptr()));
        if (!value) throw py::error_already_set();
    }
#endif
    const auto result = value.cast<NativePath>();
    if (result.empty() || result.find(NativePath::value_type{0}) != NativePath::npos) {
        throw py::value_error("arena path must be nonempty and contain no NUL");
    }
    return result;
}

py::sequence sequence(const py::handle input, const char* name) {
    if (!PyList_CheckExact(input.ptr()) && !PyTuple_CheckExact(input.ptr())) {
        throw py::type_error(std::string(name) + " must be a list or tuple");
    }
    return py::reinterpret_borrow<py::sequence>(input);
}

std::uint64_t uint64(const py::handle value, const char* name) {
    if (!PyLong_CheckExact(value.ptr())) {
        throw py::type_error(std::string(name) + " must be an integer");
    }
    const auto n = PyLong_AsUnsignedLongLong(value.ptr());
    if (PyErr_Occurred()) {
        PyErr_Clear();
        throw py::value_error(std::string(name) + " must fit an unsigned 64-bit integer");
    }
    return static_cast<std::uint64_t>(n);
}

std::uint64_t num_bytes(const std::vector<py::ssize_t>& shape, const Dtype dtype) {
    if (shape.size() > max_rank) throw py::value_error("arena tensor rank exceeds 32");
    std::uint64_t bytes = item_size(dtype);
    for (const auto dim : shape) {
        if (dim <= 0 || static_cast<std::uint64_t>(dim) > max_file_bytes / bytes) {
            throw py::value_error("unsupported arena tensor shape");
        }
        bytes *= static_cast<std::uint64_t>(dim);
    }
    return bytes;
}

std::vector<py::ssize_t> parse_shape(const py::handle value, const Dtype dtype) {
    auto seq = sequence(value, "shape");
    if (seq.size() > max_rank) throw py::value_error("arena tensor rank exceeds 32");
    std::vector<py::ssize_t> result;
    result.reserve(seq.size());
    for (const auto dim : seq) {
        const auto n = uint64(dim, "shape dimension");
        if (n == 0 || n > max_file_bytes / item_size(dtype)) {
            throw py::value_error("unsupported arena tensor shape");
        }
        result.push_back(static_cast<py::ssize_t>(n));
    }
    return result;
}

int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    throw py::value_error("sha256 must be 64 lowercase hexadecimal characters");
}

Digest parse_digest(const py::handle digest) {
    if (!PyUnicode_CheckExact(digest.ptr())) throw py::type_error("sha256 must be a string");
    const auto value = digest.cast<std::string>();
    if (value.size() != 64) throw py::value_error("sha256 must be 64 lowercase hexadecimal characters");
    Digest result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = static_cast<unsigned char>(16 * hex_nibble(value[2 * i]) + hex_nibble(value[2 * i + 1]));
    }
    return result;
}

std::vector<Entry> parse_entries(const py::handle input, const std::uint64_t size) {
    auto seq = sequence(input, "entries");
    if (seq.size() == 0 || seq.size() > max_tensors) {
        throw py::value_error("arena must have between 1 and 16384 entries");
    }
    std::vector<Entry> result;
    result.reserve(seq.size());
    std::uint64_t next_offset = 0;
    for (const auto item : seq) {
        if (!PyDict_CheckExact(item.ptr())) throw py::type_error("arena entry must be a dict");
        const auto read = py::reinterpret_borrow<py::dict>(item);
        if (read.size() < 4 || read.size() > 5 || !read.contains("slot") || !read.contains("offset") ||
            !read.contains("exact_byte_size") || !read.contains("shape") ||
            (read.size() == 5 && !read.contains("dtype"))) {
            throw py::value_error("arena entry fields must be slot, offset, exact_byte_size, shape and optional dtype");
        }
        auto dtype = Dtype::float32;
        if (read.contains("dtype")) {
            const py::object value = read["dtype"];
            if (!PyUnicode_CheckExact(value.ptr())) {
                throw py::value_error("arena entry dtype must be float16 or float32");
            }
            const auto name = value.cast<std::string>();
            if (name == "float16") dtype = Dtype::float16;
            else if (name != "float32") throw py::value_error("arena entry dtype must be float16 or float32");
        }
        const auto slot = uint64(read["slot"], "slot");
        const auto offset = uint64(read["offset"], "offset");
        const auto bytes = uint64(read["exact_byte_size"], "exact_byte_size");
        auto shape = parse_shape(read["shape"], dtype);
        if (slot != result.size()) throw py::value_error("arena slots must be consecutive and ordered from zero");
        if (offset != next_offset || bytes != num_bytes(shape, dtype) || bytes > size - next_offset) {
            throw py::value_error("arena entries must exactly cover contiguous non-overlapping FP16/FP32 tensors");
        }
        result.push_back({offset, bytes, std::move(shape), dtype});
        next_offset += bytes;
    }
    if (next_offset != size) throw py::value_error("arena entries do not cover the arena byte length");
    return result;
}

std::vector<TensorStorage> read_arena(
    const NativePath& path, std::uint64_t size, const Digest& expected, const std::vector<Entry>& entries
) {
#ifdef _WIN32
    const auto file = windows::File::open_path(path);
    if (!file.is_plain(false)) throw std::invalid_argument("arena must be a regular file");
    if (file.stat().size != size) {
#else
    const Fd file(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
    struct stat status {};
    if (::fstat(file.get(), &status) < 0) io_error();
    if (!S_ISREG(status.st_mode)) throw std::invalid_argument("arena must be a regular file");
    if (status.st_size < 0 || static_cast<std::uint64_t>(status.st_size) != size) {
#endif
        throw std::invalid_argument("arena exact_byte_size does not match the file");
    }
    std::vector<TensorStorage> data;
    data.reserve(entries.size());
    detail::Sha256 md;
    for (const auto& entry : entries) {
        const auto bytes = static_cast<std::size_t>(entry.bytes);
        const auto count_elements = static_cast<std::size_t>(entry.bytes / item_size(entry.dtype));
        auto& storage = data.emplace_back();
        if (entry.dtype == Dtype::float16) storage.emplace<std::vector<std::uint16_t>>(count_elements);
        else storage.emplace<std::vector<float>>(count_elements);
        auto* raw = std::visit([](auto& values) { return reinterpret_cast<unsigned char*>(values.data()); }, storage);
        for (std::size_t position = 0; position < bytes;) {
            const auto take = std::min(chunk_bytes, bytes - position);
#ifdef _WIN32
            const auto read = file.read(raw + position, take);
#else
            const auto count = ::read(file.get(), raw + position, take);
            if (count < 0) {
                if (errno == EINTR) continue;
                io_error();
            }
            const auto read = static_cast<std::size_t>(count);
#endif
            if (read == 0) throw std::invalid_argument("arena ended before its exact_byte_size");
            md.update(raw + position, read);
            position += read;
        }
    }
    unsigned char extra = 0;
#ifdef _WIN32
    const auto trailing = file.read(&extra, 1);
#else
    ssize_t trailing;
    do { trailing = ::read(file.get(), &extra, 1); } while (trailing < 0 && errno == EINTR);
    if (trailing < 0) io_error();
#endif
    if (trailing != 0) throw std::invalid_argument("arena exceeds its exact_byte_size");
    Digest actual{};
    md.finish(actual);
    if (!detail::digest_equal(expected, actual)) {
        throw std::invalid_argument("arena SHA-256 does not match the manifest");
    }
    return data;
}

class ShieldArena : public std::enable_shared_from_this<ShieldArena> {
public:
    ShieldArena(std::vector<Entry> entries, std::vector<TensorStorage> data, const std::size_t size)
        : entries_(std::move(entries)), data_(std::move(data)), size_(size) {}

    [[nodiscard]] std::size_t tensor_count() const noexcept { return entries_.size(); }
    [[nodiscard]] std::size_t exact_byte_size() const noexcept { return size_; }

    py::array tensor(const py::handle index) {
        const auto slot = uint64(index, "slot");
        if (slot >= entries_.size()) throw py::index_error("arena tensor slot out of range");
        const auto n = static_cast<std::size_t>(slot);
        const auto& entry = entries_[n];
        std::vector<py::ssize_t> strides(entry.shape.size());
        auto stride = static_cast<py::ssize_t>(item_size(entry.dtype));
        for (auto k = strides.size(); k > 0; --k) {
            strides[k - 1] = stride;
            stride *= entry.shape[k - 1];  // Bounded by validated entry byte length.
        }
        const auto* ptr = std::visit([](const auto& values) { return static_cast<const void*>(values.data()); }, data_[n]);
        py::array view(numpy_dtype(entry.dtype), entry.shape, strides, ptr, py::cast(shared_from_this()));
        view.attr("setflags")(py::arg("write") = false);
        return view;
    }
private:
    const std::vector<Entry> entries_;
    const std::vector<TensorStorage> data_;
    const std::size_t size_;
};

std::shared_ptr<ShieldArena> load_shield_arena(const py::handle file, const py::handle table,
        const py::handle exact_byte_size, const py::handle sha256) {
    require_little_endian();
    const auto path = fs_path(file);
    const auto size = uint64(exact_byte_size, "exact_byte_size");
    if (size == 0 || size > max_file_bytes || size % sizeof(std::uint16_t) != 0) {
        throw py::value_error("arena byte length must be a multiple of two within the 16 GiB limit");
    }
    auto entries = parse_entries(table, size);
    const auto digest = parse_digest(sha256);
    try {
        py::gil_scoped_release release;
        auto data = read_arena(path, size, digest, entries);
        return std::make_shared<ShieldArena>(std::move(entries), std::move(data), static_cast<std::size_t>(size));
    } catch (const IoError& error) {
        io_to_python(path, error);
    }
}

struct Source {
    py::array owner;
    const unsigned char* bytes;
    std::uint64_t size;
};

#ifndef _WIN32
void cleanup_created(const NativePath& path, const struct stat& initial) noexcept {
    struct stat current {};
    if (::lstat(path.c_str(), &current) == 0 &&
        current.st_dev == initial.st_dev && current.st_ino == initial.st_ino) {
        (void)::unlink(path.c_str());
    }
}
#endif

void write_arena(const NativePath& path, const std::vector<Source>& sources) {
#ifdef _WIN32
    auto file = windows::File::create_exclusive(path);
#else
    Fd file(::open(path.c_str(), O_WRONLY | O_CLOEXEC | O_NOFOLLOW | O_CREAT | O_EXCL, 0600));
    struct stat initial {};
    if (::fstat(file.get(), &initial) < 0) io_error();
#endif
    try {
        for (const auto& source : sources) {
            for (std::size_t position = 0; position < static_cast<std::size_t>(source.size);) {
                const auto take = std::min(chunk_bytes, static_cast<std::size_t>(source.size) - position);
#ifdef _WIN32
                position += file.write(source.bytes + position, take);
#else
                const auto count = ::write(file.get(), source.bytes + position, take);
                if (count < 0) {
                    if (errno == EINTR) continue;
                    io_error();
                }
                if (count == 0) throw IoError{EIO};
                position += static_cast<std::size_t>(count);
#endif
            }
        }
#ifdef _WIN32
        file.sync();
#else
        while (::fsync(file.get()) < 0) {
            if (errno != EINTR) io_error();
        }
#endif
        file.close_checked();
    } catch (...) {
#ifdef _WIN32
        file.delete_on_close();
#else
        cleanup_created(path, initial);
#endif
        throw;
    }
}

py::list write_shield_arena(const py::handle file, const py::handle tensors) {
    require_little_endian();
    const auto path = fs_path(file);
    auto seq = sequence(tensors, "tensors");
    if (seq.size() == 0 || seq.size() > max_tensors) {
        throw py::value_error("arena must have between 1 and 16384 tensors");
    }
    std::vector<Source> sources;
    sources.reserve(seq.size());
    py::list entries;
    std::uint64_t offset = 0;
    for (const auto item : seq) {
        if (!py::isinstance<py::array>(item)) throw py::type_error("arena tensor must be a NumPy ndarray");
        auto array = py::reinterpret_borrow<py::array>(item);
        auto dtype = Dtype::float32;
        if (array.dtype().is(numpy_dtype(Dtype::float16))) dtype = Dtype::float16;
        else if (!array.dtype().is(numpy_dtype(Dtype::float32))) {
            throw py::type_error("arena tensor must have native-endian float16 or float32 dtype");
        }
        if ((array.flags() & py::array::c_style) == 0) {
            throw py::value_error("arena tensor must be C-contiguous");
        }
        std::vector<py::ssize_t> dimension(array.shape(), array.shape() + array.ndim());
        const auto bytes = num_bytes(dimension, dtype);
        if (bytes > max_file_bytes - offset) throw py::value_error("arena exceeds the 16 GiB limit");
        py::list shape;
        for (const auto dim : dimension) shape.append(dim);
        py::dict entry;
        entry["slot"] = sources.size();
        entry["offset"] = offset;
        entry["exact_byte_size"] = bytes;
        entry["shape"] = shape;
        if (dtype == Dtype::float16) entry["dtype"] = "float16";
        entries.append(entry);
        const auto* raw = static_cast<const unsigned char*>(array.data());
        sources.push_back({std::move(array), raw, bytes});
        offset += bytes;
    }
    try {
        // Caller retains exclusive control of source contents during the write.
        py::gil_scoped_release release;
        write_arena(path, sources);
    } catch (const IoError& error) {
        io_to_python(path, error);
    }
    return entries;
}

} // namespace

void bind_arena(py::module_& module) {
    py::class_<ShieldArena, std::shared_ptr<ShieldArena>>(module, "ShieldArena")
        .def("tensor", &ShieldArena::tensor, py::arg("slot"), "Read-only view with the arena as its owner.")
        .def_property_readonly("tensor_count", &ShieldArena::tensor_count)
        .def_property_readonly("exact_byte_size", &ShieldArena::exact_byte_size)
        .def("__len__", &ShieldArena::tensor_count);
    module.def("write_shield_arena", &write_shield_arena, py::arg("path"), py::arg("tensors"),
               "Exclusively create a headerless FP16/FP32 arena from contiguous ndarrays; return its numeric table.");
    module.def("load_shield_arena", &load_shield_arena, py::arg("path"), py::arg("entries"),
               py::arg("exact_byte_size"), py::arg("sha256"),
               "Load owned FP16/FP32 bytes; verify the exact size, SHA-256, and full numeric coverage.");
}

} // namespace shieldtorch
