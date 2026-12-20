#include <pybind11/pybind11.h>

#include "sha256_platform.hpp"

#ifdef _WIN32
#include "windows_file.hpp"
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <cerrno>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <set>
#endif

namespace py = pybind11;
namespace shieldtorch {
namespace {

constexpr std::size_t kMaxPath = 1024;
constexpr std::size_t kMaxFiles = 16384;
constexpr std::uint64_t kMaxSize = UINT64_C(0x7fffffffffffffff);
constexpr std::size_t kBufferSize = 1U << 20;
using Digest = detail::Sha256Digest;
#ifdef _WIN32
using NativePath = std::wstring;
#else
using NativePath = std::string;
#endif

class VerificationError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

#ifndef _WIN32
struct IoError {
    int number;
    std::string path;
};

[[noreturn]] void io_error(const std::string& path, const int number = errno) {
    throw IoError{number, path};
}

class Fd {
public:
    explicit Fd(int fd) noexcept : fd_(fd) {}
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    Fd(Fd&& rhs) noexcept : fd_(std::exchange(rhs.fd_, -1)) {}
    Fd& operator=(Fd&& rhs) noexcept {
        if (this != &rhs) {
            if (fd_ >= 0) ::close(fd_);
            fd_ = std::exchange(rhs.fd_, -1);
        }
        return *this;
    }
    ~Fd() {
        if (fd_ >= 0) ::close(fd_);
    }
    [[nodiscard]] int get() const noexcept { return fd_; }
private:
    int fd_;
};
#endif

struct Member {
    std::string name;
    std::vector<std::string> components;
    std::uint64_t size;
    Digest digest;
};

NativePath filesystem_root(const py::handle root) {
    if (!PyUnicode_Check(root.ptr())) throw py::type_error("bundle root must be a string");
#ifdef _WIN32
    const auto path = root.cast<NativePath>();
#else
    const py::object encoded = py::reinterpret_steal<py::object>(PyUnicode_EncodeFSDefault(root.ptr()));
    if (!encoded) throw py::error_already_set();
    const auto path = encoded.cast<NativePath>();
#endif
    if (path.empty() || path.find(NativePath::value_type{0}) != NativePath::npos) {
        throw py::value_error("bundle root must be a nonempty path");
    }
    return path;
}

unsigned int hex_digit(char c) {
    if (c >= '0' && c <= '9') return static_cast<unsigned int>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<unsigned int>(c - 'a') + 10U;
    throw py::value_error("sha256 must be 64 lowercase hexadecimal characters");
}

#ifdef _WIN32
bool is_dos_device_component(std::string_view component) {
    auto stem = component.substr(0, component.find('.'));
    while (!stem.empty() && stem.back() == ' ') stem.remove_suffix(1);
    std::string device(stem);
    for (auto& ch : device) {
        if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
    }
    if (device == "CON" || device == "PRN" || device == "AUX" || device == "NUL" ||
        device == "CONIN$" || device == "CONOUT$") return true;
    if (!device.starts_with("COM") && !device.starts_with("LPT")) return false;
    const auto suffix = std::string_view(device).substr(3);
    return (suffix.size() == 1 && suffix[0] >= '1' && suffix[0] <= '9') ||
        suffix == "\xC2\xB9" || suffix == "\xC2\xB2" || suffix == "\xC2\xB3";
}
#endif

Member make_member(const py::handle path, const py::handle size, const py::handle digest) {
    if (!PyUnicode_CheckExact(path.ptr())) throw py::type_error("bundle path must be a string");
    const auto name = path.cast<std::string>();
    if (name.empty() || name.size() > kMaxPath || !path.attr("isprintable")().cast<bool>() ||
        name.find_first_of("\\:") != std::string::npos) {
        throw py::value_error("bundle paths must be canonical, relative POSIX paths");
    }
    std::vector<std::string> components;
    const std::string_view view(name);
    for (std::size_t offset = 0;;) {
        const auto next = view.find('/', offset);
        const auto part = view.substr(offset, next == view.npos ? view.npos : next - offset);
        if (part.empty() || part == "." || part == "..") {
            throw py::value_error("bundle paths must be canonical, relative POSIX paths");
        }
#ifdef _WIN32
        if (part.find_first_of("<>\"|?*") != part.npos || part.back() == '.' || part.back() == ' ' ||
            is_dos_device_component(part)) {
            throw VerificationError("unsupported Windows bundle path: " + name);
        }
#endif
        components.emplace_back(part);
        if (next == view.npos) break;
        offset = next + 1;
    }
    if (!PyLong_CheckExact(size.ptr())) {
        throw py::type_error("exact_byte_size must be a nonnegative supported integer");
    }
    const auto bytes = PyLong_AsUnsignedLongLong(size.ptr());
    if (PyErr_Occurred()) {
        PyErr_Clear();
        throw py::value_error("exact_byte_size must be a nonnegative supported integer");
    }
    if (bytes > kMaxSize) throw py::value_error("exact_byte_size must be a nonnegative supported integer");
    if (!PyUnicode_CheckExact(digest.ptr())) throw py::type_error("sha256 must be a string");
    const auto hex = digest.cast<std::string>();
    if (hex.size() != 64) throw py::value_error("sha256 must be 64 lowercase hexadecimal characters");

    Digest decoded{};
    for (std::size_t i = 0; i < decoded.size(); ++i) {
        decoded[i] = static_cast<unsigned char>((hex_digit(hex[2 * i]) << 4U) | hex_digit(hex[2 * i + 1]));
    }
    return Member{name, std::move(components), static_cast<std::uint64_t>(bytes), decoded};
}

#ifndef _WIN32
struct stat fstat_checked(int fd, const std::string& label) {
    struct stat item {};
    if (::fstat(fd, &item) != 0) io_error(label);
    return item;
}

bool same_identity(const struct stat& a, const struct stat& b) noexcept {
    return a.st_dev == b.st_dev && a.st_ino == b.st_ino;
}

bool same_observation(const struct stat& a, const struct stat& b) noexcept {
#ifdef __APPLE__
    const auto am = a.st_mtimespec, bm = b.st_mtimespec;
    const auto ac = a.st_ctimespec, bc = b.st_ctimespec;
#else
    const auto am = a.st_mtim, bm = b.st_mtim;
    const auto ac = a.st_ctim, bc = b.st_ctim;
#endif
    return same_identity(a, b) && a.st_size == b.st_size &&
        am.tv_sec == bm.tv_sec && am.tv_nsec == bm.tv_nsec &&
        ac.tv_sec == bc.tv_sec && ac.tv_nsec == bc.tv_nsec;
}

Fd open_bundle_root(const std::string& root) {
    struct stat observed {};
    if (::lstat(root.c_str(), &observed) != 0) io_error(root);
    if (!S_ISDIR(observed.st_mode)) {
        throw VerificationError("expected a real, non-symlink bundle directory: " + root);
    }
    Fd opened(::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    if (opened.get() < 0) io_error(root);
    if (!same_identity(observed, fstat_checked(opened.get(), root))) {
        throw VerificationError("bundle root changed while opening");
    }
    return opened;
}

Fd open_member(int root, const Member& member) {
    Fd owned(-1);
    for (std::size_t i = 0; i < member.components.size(); ++i) {
        const auto& component = member.components[i];
        const bool leaf = i + 1 == member.components.size();
        struct stat observed {};
        if (::fstatat(root, component.c_str(), &observed, AT_SYMLINK_NOFOLLOW) != 0) {
            io_error(member.name);
        }
        if (leaf && !S_ISREG(observed.st_mode)) {
            throw VerificationError("expected a regular, non-symlink bundle file: " + member.name);
        }
        if (!leaf && !S_ISDIR(observed.st_mode)) {
            throw VerificationError("expected a real, non-symlink bundle directory: " + member.name);
        }
        const auto flags = O_RDONLY | O_NOFOLLOW | O_CLOEXEC | (leaf ? O_NONBLOCK : O_DIRECTORY);
        Fd opened(::openat(root, component.c_str(), flags));
        if (opened.get() < 0) io_error(member.name);
        if (!same_identity(observed, fstat_checked(opened.get(), member.name))) {
            throw VerificationError("bundle member changed while opening: " + member.name);
        }
        owned = std::move(opened);
        root = owned.get();
    }
    return owned;
}
#else
struct WindowsNameLess {
    bool operator()(const std::wstring& left, const std::wstring& right) const {
        const auto order = CompareStringOrdinal(left.c_str(), static_cast<int>(left.size()),
                                                right.c_str(), static_cast<int>(right.size()), TRUE);
        if (order == 0) throw std::runtime_error("could not compare Windows bundle paths");
        return order == CSTR_LESS_THAN;
    }
};

windows::File open_bundle_root(const NativePath& root) {
    auto opened = windows::File::open_path(root, true);
    if (!opened.is_plain(true)) {
        throw VerificationError("expected a real, non-symlink bundle directory");
    }
    return opened;
}

windows::File open_member(const windows::File& root, const Member& member) {
    windows::File owned;
    const auto* parent = &root;
    for (std::size_t i = 0; i < member.components.size(); ++i) {
        const bool leaf = i + 1 == member.components.size();
        auto component = windows::utf8_to_wide(member.components[i]);
        auto opened = windows::File::open_member(*parent, component, !leaf);
        if (!opened.is_plain(!leaf)) {
            throw VerificationError((leaf ? "expected a regular, non-symlink bundle file: "
                                          : "expected a real, non-symlink bundle directory: ") + member.name);
        }
        owned = std::move(opened);
        parent = &owned;
    }
    return owned;
}
#endif

#ifdef _WIN32
void verify_one(const windows::File& root, const Member& member, std::vector<unsigned char>& buffer) {
#else
void verify_one(const Fd& root, const Member& member, std::vector<unsigned char>& buffer) {
#endif
#ifdef _WIN32
    const auto file = open_member(root, member);
    const auto observed = file.stat();
    if (observed.size != member.size) {
#else
    const auto file = open_member(root.get(), member);
    const auto observed = fstat_checked(file.get(), member.name);
    if (!S_ISREG(observed.st_mode)) {
        throw VerificationError("expected a regular, non-symlink bundle file: " + member.name);
    }
    if (observed.st_size < 0 || static_cast<std::uint64_t>(observed.st_size) != member.size) {
#endif
        throw VerificationError("exact_byte_size mismatch for " + member.name);
    }
    detail::Sha256 md;
    std::uint64_t total = 0;
    for (;;) {
#ifdef _WIN32
        const auto count = file.read(buffer.data(), buffer.size());
#else
        const auto n = ::read(file.get(), buffer.data(), buffer.size());
        if (n < 0) {
            if (errno == EINTR) continue;
            io_error(member.name);
        }
        const auto count = static_cast<std::size_t>(n);
#endif
        if (count == 0) break;
        if (count > member.size - total) {
            throw VerificationError("bundle member changed size while reading: " + member.name);
        }
        total += count;
        md.update(buffer.data(), count);
    }
#ifdef _WIN32
    if (total != member.size || !(observed == file.stat())) {
#else
    if (total != member.size || !same_observation(observed, fstat_checked(file.get(), member.name))) {
#endif
        throw VerificationError("bundle member changed while reading: " + member.name);
    }
    Digest actual{};
    md.finish(actual);
    if (!detail::digest_equal(actual, member.digest)) {
        throw VerificationError("SHA-256 mismatch for " + member.name);
    }
}

void run_verify(const NativePath& root, const std::vector<Member>& members) {
#ifdef _WIN32
    const std::string* member_name = nullptr;
#endif
    try {
        const py::gil_scoped_release release;
        const auto handle = open_bundle_root(root);
        std::vector<unsigned char> buffer(kBufferSize);
        for (const auto& member : members) {
#ifdef _WIN32
            member_name = &member.name;
#endif
            verify_one(handle, member, buffer);
        }
#ifdef _WIN32
    } catch (const windows::IoError& error) {
        const auto filename = member_name ? py::cast(*member_name) : py::cast(root);
        PyErr_SetExcFromWindowsErrWithFilenameObject(PyExc_OSError, static_cast<int>(error.code), filename.ptr());
        throw py::error_already_set();
#else
    } catch (const IoError& error) {
        errno = error.number;
        PyErr_SetFromErrnoWithFilename(PyExc_OSError, error.path.c_str());
        throw py::error_already_set();
#endif
    }
}

} // namespace

void bind_verify(py::module_& module) {
    py::register_exception<VerificationError>(module, "BundleVerificationError", PyExc_ValueError);
    module.def(
        "verify_member",
        [](const py::handle root, const py::handle path, const py::handle size, const py::handle digest) {
            run_verify(filesystem_root(root), {make_member(path, size, digest)});
        },
        py::arg("root"), py::arg("path"), py::arg("exact_byte_size"), py::arg("sha256"),
        "Check one named regular file against an exact size and SHA-256 digest.");
    module.def(
        "verify_bundle",
        [](const py::handle root, const py::handle entries) {
            if (!PyTuple_CheckExact(entries.ptr()) && !PyList_CheckExact(entries.ptr())) {
                throw py::type_error("bundle entries must be a list or tuple");
            }
            const auto sequence = py::reinterpret_borrow<py::sequence>(entries);
            const auto count = sequence.size();
            if (count == 0 || count > kMaxFiles) {
                throw py::value_error("bundle inventory is empty or too large");
            }
            std::vector<Member> members;
            members.reserve(count);
#ifdef _WIN32
            std::set<std::wstring, WindowsNameLess> names;
#else
            std::unordered_set<std::string> names;
#endif
            for (const auto row : sequence) {
                if (!PyTuple_CheckExact(row.ptr()) && !PyList_CheckExact(row.ptr())) {
                    throw py::type_error("each bundle entry must be a list or tuple");
                }
                const auto fields = py::reinterpret_borrow<py::sequence>(row);
                if (fields.size() != 3) throw py::value_error("each bundle entry must have three fields");
                auto member = make_member(fields[0], fields[1], fields[2]);
#ifdef _WIN32
                if (!names.insert(fields[0].cast<std::wstring>()).second) {
                    throw VerificationError("duplicate or case-equivalent Windows bundle member: " + member.name);
                }
#else
                if (!names.insert(member.name).second) throw py::value_error("duplicate bundle member");
#endif
                members.emplace_back(std::move(member));
            }
            run_verify(filesystem_root(root), members);
        },
        py::arg("root"), py::arg("entries"),
        "Check an exact file inventory while retaining a single root directory handle.");
}

} // namespace shieldtorch
