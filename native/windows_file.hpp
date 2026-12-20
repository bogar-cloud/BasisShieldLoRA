#pragma once

#ifndef _WIN32
#error windows_file.hpp is only for the Windows backend
#endif

#include <windows.h>
#include <winternl.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace shieldtorch::windows {

struct IoError { DWORD code; };

[[noreturn]] inline void io_error() { throw IoError{GetLastError()}; }

inline std::wstring utf8_to_wide(std::string_view input) {
    if (input.empty()) return {};
    if (input.size() > static_cast<std::size_t>((std::numeric_limits<int>::max)())) {
        throw std::invalid_argument("Windows path exceeds the supported length");
    }
    const auto length = static_cast<int>(input.size());
    const auto count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, input.data(), length, nullptr, 0);
    if (count == 0) io_error();
    std::wstring output(static_cast<std::size_t>(count), L'\0');
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, input.data(), length, output.data(), count) != count) {
        io_error();
    }
    return output;
}

struct FileState {
    std::uint64_t size;
    LONGLONG modified;
    LONGLONG changed;

    bool operator==(const FileState&) const = default;
};

class File {
public:
    File() noexcept = default;
    explicit File(HANDLE handle) : handle_(handle) { if (handle_ == INVALID_HANDLE_VALUE) io_error(); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    File(File&& rhs) noexcept : handle_(std::exchange(rhs.handle_, INVALID_HANDLE_VALUE)) {}
    File& operator=(File&& rhs) noexcept {
        if (this != &rhs) {
            if (handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
            handle_ = std::exchange(rhs.handle_, INVALID_HANDLE_VALUE);
        }
        return *this;
    }
    ~File() { if (handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_); }

    // FILE_FLAG_OPEN_REPARSE_POINT opens the named object, not its target.
    // The caller must validate that the returned handle has the expected type.
    static File open_path(const std::wstring& path, bool directory = false) {
        const auto sharing = directory ? (FILE_SHARE_READ | FILE_SHARE_WRITE) : FILE_SHARE_READ;
        return File(CreateFileW(path.c_str(), GENERIC_READ, sharing, nullptr, OPEN_EXISTING,
                                FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS, nullptr));
    }

    static File open_member(const File& parent, std::wstring& component, bool directory) {
        if (component.size() >= (std::numeric_limits<USHORT>::max)() / sizeof(wchar_t)) {
            throw std::invalid_argument("bundle path component exceeds the Windows length limit");
        }
        // NtCreateFile accepts a path relative to an open directory handle. Open
        // just one component at a time (as openat on Linux does) and inspect the
        // returned handle before traversing it; never resolve a reparse point.
        constexpr ULONG file_open = 0x00000001UL;
        constexpr ULONG file_synchronous_io_nonalert = 0x00000020UL;
        constexpr ULONG file_open_reparse_point = 0x00200000UL;
        constexpr ULONG obj_case_insensitive = 0x00000040UL;
        const auto byte_count = static_cast<USHORT>(component.size() * sizeof(wchar_t));
        UNICODE_STRING name{byte_count, static_cast<USHORT>(byte_count + sizeof(wchar_t)), component.data()};
        OBJECT_ATTRIBUTES attrs{};
        attrs.Length = static_cast<ULONG>(sizeof(attrs));
        attrs.RootDirectory = parent.handle_;
        attrs.ObjectName = &name;
        attrs.Attributes = obj_case_insensitive;

        const auto library = GetModuleHandleW(L"ntdll.dll");
        if (library == nullptr) io_error();
        using Open = NTSTATUS (NTAPI*)(PHANDLE, ACCESS_MASK, POBJECT_ATTRIBUTES, PIO_STATUS_BLOCK,
                                       PLARGE_INTEGER, ULONG, ULONG, ULONG, ULONG, PVOID, ULONG);
        using StatusError = ULONG (NTAPI*)(NTSTATUS);
        const auto open = reinterpret_cast<Open>(GetProcAddress(library, "NtCreateFile"));
        if (open == nullptr) io_error();
        const auto translate = reinterpret_cast<StatusError>(GetProcAddress(library, "RtlNtStatusToDosError"));
        if (translate == nullptr) io_error();
        IO_STATUS_BLOCK result{};
        HANDLE handle = INVALID_HANDLE_VALUE;
        const auto sharing = directory ? (FILE_SHARE_READ | FILE_SHARE_WRITE) : FILE_SHARE_READ;
        const auto status = open(&handle, FILE_GENERIC_READ, &attrs, &result, nullptr, 0, sharing, file_open,
                                 file_synchronous_io_nonalert | file_open_reparse_point, nullptr, 0);
        if (status < 0) throw IoError{translate(status)};
        return File(handle);
    }

    static File create_exclusive(const std::wstring& path) {
        // DELETE is used only on error to clean up this exact newly created file.
        return File(CreateFileW(path.c_str(), GENERIC_WRITE | DELETE, 0, nullptr, CREATE_NEW,
                                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr));
    }

    [[nodiscard]] bool is_plain(bool directory) const {
        if (GetFileType(handle_) != FILE_TYPE_DISK) return false;
        FILE_ATTRIBUTE_TAG_INFO info{};
        if (!GetFileInformationByHandleEx(handle_, FileAttributeTagInfo, &info, sizeof(info))) io_error();
        const auto attrs = info.FileAttributes;
        return !(attrs & FILE_ATTRIBUTE_REPARSE_POINT) && static_cast<bool>(attrs & FILE_ATTRIBUTE_DIRECTORY) == directory;
    }

    [[nodiscard]] FileState stat() const {
        FILE_STANDARD_INFO info{};
        if (!GetFileInformationByHandleEx(handle_, FileStandardInfo, &info, sizeof(info))) io_error();
        FILE_BASIC_INFO times{};
        if (!GetFileInformationByHandleEx(handle_, FileBasicInfo, &times, sizeof(times))) io_error();
        if (info.EndOfFile.QuadPart < 0) throw IoError{ERROR_FILE_INVALID};
        return {static_cast<std::uint64_t>(info.EndOfFile.QuadPart),
                times.LastWriteTime.QuadPart, times.ChangeTime.QuadPart};
    }

    [[nodiscard]] std::size_t read(unsigned char* data, std::size_t capacity) const {
        DWORD count = 0;
        if (!ReadFile(handle_, data, checked_count(capacity), &count, nullptr)) {
            if (GetLastError() == ERROR_HANDLE_EOF) return 0;
            io_error();
        }
        return count;
    }

    [[nodiscard]] std::size_t write(const unsigned char* data, std::size_t size) const {
        DWORD count = 0;
        if (!WriteFile(handle_, data, checked_count(size), &count, nullptr)) io_error();
        if (count == 0) throw IoError{ERROR_WRITE_FAULT};
        return count;
    }

    void sync() const { if (!FlushFileBuffers(handle_)) io_error(); }

    void close_checked() {
        if (!CloseHandle(handle_)) io_error();
        handle_ = INVALID_HANDLE_VALUE;
    }

    void delete_on_close() const noexcept {
        FILE_DISPOSITION_INFO clear{TRUE};
        (void)SetFileInformationByHandle(handle_, FileDispositionInfo, &clear, sizeof(clear));
    }

private:
    static DWORD checked_count(std::size_t size) {
        if (size > (std::numeric_limits<DWORD>::max)()) {
            throw std::overflow_error("Windows file I/O count exceeds DWORD");
        }
        return static_cast<DWORD>(size);
    }

    HANDLE handle_ = INVALID_HANDLE_VALUE;
};

} // namespace shieldtorch::windows
