// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cerrno>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace xe2::imagegen {
inline bool read_all_fd(int fd, char* data, size_t remaining) {
    while (remaining) {
        const auto n = ::read(fd, data, remaining);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        data += n;
        remaining -= n;
    }
    return true;
}

inline bool write_all_fd(int fd, const char* data, size_t remaining) {
    while (remaining) {
        const auto n = ::write(fd, data, remaining);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        data += n;
        remaining -= n;
    }
    return true;
}

inline std::string read_regular_file_bounded(const std::filesystem::path& path, size_t limit) {
    struct File {
        int fd;
        ~File() { if (fd >= 0) ::close(fd); }
    } file{::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)};
    if (file.fd < 0) throw std::system_error(errno, std::generic_category(), "Cannot open file");
    struct stat st{};
    if (::fstat(file.fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0 || uint64_t(st.st_size) > limit)
        throw std::runtime_error("Invalid file type or size");
    std::string data(st.st_size, '\0');
    if (!read_all_fd(file.fd, data.data(), data.size())) throw std::runtime_error("Incomplete file");
    char extra;
    ssize_t n;
    do { n = ::read(file.fd, &extra, 1); } while (n < 0 && errno == EINTR);
    if (n != 0) throw std::runtime_error("File changed during read");
    return data;
}

inline std::filesystem::path confined_path(const std::filesystem::path& base,
                                             const std::filesystem::path& input) {
    namespace fs = std::filesystem;
    if (input.empty() || input.is_absolute() || input.native().find('\0') != std::string::npos)
        throw std::invalid_argument("Expected a relative file name");
    const auto root = fs::weakly_canonical(fs::absolute(base.empty() ? "." : base));
    // weakly_canonical alone treats dangling links as nonexistent tails.
    auto prefix = root;
    for (const auto& part : input) {
        prefix /= part;
        if (fs::is_symlink(prefix) && !fs::exists(prefix))
            throw std::invalid_argument("Dangling link in input path");
    }
    const auto path = fs::weakly_canonical(root / input);
    const auto rel = path.lexically_relative(root);
    if (rel.empty() || *rel.begin() == ".." || rel == ".")
        throw std::invalid_argument("File outside input directory");
    return path;
}
} // namespace xe2::imagegen
