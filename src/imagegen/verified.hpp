// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "sha256.hpp"
#include "file_io.hpp"
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace xe2::imagegen {
// Only trust receipts in the operator's private cache. The expected digest
// comes from the model contract, never from the receipt. A cache miss or
// unavailable cache falls back to reading and hashing the entire file.
inline std::string file_version(const std::filesystem::path& path) {
    struct stat s{};
    const auto real = std::filesystem::canonical(path);
    if (::stat(real.c_str(), &s) || !S_ISREG(s.st_mode))
        throw std::runtime_error("expected a regular checkpoint file");
    using std::to_string;
    return to_string(s.st_dev)+"."+to_string(s.st_ino)+"."+to_string(s.st_size)+"."+
        to_string(s.st_mtim.tv_sec)+"."+to_string(s.st_mtim.tv_nsec)+"."+
        to_string(s.st_ctim.tv_sec)+"."+to_string(s.st_ctim.tv_nsec)+":"+real.string();
}

class Verification {
    int dir = -1;
    std::string key, receipt;
    static std::string hash(const std::string& value) {
        return sha256_hex(sha256_bytes({reinterpret_cast<const uint8_t*>(value.data()),value.size()}));
    }
public:
    Verification(const std::filesystem::path& path, const std::string& digest, const std::string& version) {
        const auto* root = std::getenv("XE_IMAGEGEN_VERIFIED_CACHE");
        if (!root || !*root) return;
        key = hash(std::filesystem::canonical(path).string())+".verified";
        receipt = hash("xe-imagen-sha256-v1:"+digest+":"+version);
        if (::mkdir(root,0700) && errno!=EEXIST) {
            std::perror("Cannot create verification cache");
            return;
        }
        dir = ::open(root,O_DIRECTORY|O_RDONLY|O_NOFOLLOW|O_CLOEXEC);
        if (dir < 0) std::perror("Cannot open verification cache");
        struct stat st{};
        if (dir>=0 && (::fstat(dir,&st) || st.st_uid!=::geteuid() || (st.st_mode&0777)!=0700)) {
            std::fprintf(stderr, "Ignoring unsafe verification cache directory\n");
            ::close(dir);
            dir = -1;
        }
    }
    Verification(const Verification&) = delete;
    Verification& operator=(const Verification&) = delete;
    ~Verification() { if (dir>=0) ::close(dir); }
    bool hit() const {
        if (dir<0) return false;
        int fd = ::openat(dir,key.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
        if (fd<0) return false;
        struct stat st{};
        char data[64];
        const bool ok = !::fstat(fd,&st) && S_ISREG(st.st_mode) && st.st_nlink==1 &&
            st.st_uid==::geteuid() && (st.st_mode&0777)==0400 && st.st_size==64 &&
            read_all_fd(fd,data,sizeof(data)) && std::string_view(data,64)==receipt;
        ::close(fd);
        return ok;
    }
    void publish() const {
        if (dir<0) return;
        static std::atomic<unsigned> next{};
        const auto tmp = key+"."+std::to_string(::getpid())+"."+std::to_string(next++);
        int fd = ::openat(dir,tmp.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);
        if (fd<0) return;
        bool ok = write_all_fd(fd,receipt.data(),receipt.size()) && !::fchmod(fd,0400) && !::fsync(fd);
        if (::close(fd) || !ok || ::renameat(dir,tmp.c_str(),dir,key.c_str()))
            ::unlinkat(dir,tmp.c_str(),0);
    }
};
} // namespace xe2::imagegen
