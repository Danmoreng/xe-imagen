// SPDX-License-Identifier: Apache-2.0
// Retrieval protocol adapted from BetterSearch.
// See third_party/BetterSearch-LICENSE.txt and NOTICE.
#include "embedding.hpp"
#include <chrono>
#include <iostream>
#include <cerrno>
#include <spawn.h>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>
#ifndef XE_SAFETENSORS_CPU_ONLY
#include "gemma/engine.hpp"
#endif
namespace xe2::imagegen {
namespace fs = std::filesystem;
static void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

static constexpr size_t packet_limit = 8192;
static ssize_t send_frame(int fd, const void* data, size_t size) {
    ssize_t n;
    do {
        n = ::send(fd, data, size, MSG_NOSIGNAL);
    } while (n < 0 && errno == EINTR);
    return n;
}
static ssize_t receive_frame(int fd, void* data, size_t size) {
    ssize_t n;
    do {
        n = ::recv(fd, data, size, MSG_TRUNC);
    } while (n < 0 && errno == EINTR);
    return n;
}

#ifndef XE_SAFETENSORS_CPU_ONLY
int gallery_worker(const fs::path& dir, std::string mode) {
    const bool gpu = mode == "b70" || mode == "query-b70";
    const bool images = mode == "b70" || mode == "cpu";
    check(images || mode == "query" || mode == "query-b70", "Unknown embedding mode");
    verify_gallery_models(dir, images);
    gemma::Engine engine(dir, images, gpu ? gemma::gpu() : gemma::cpu());
    char data[packet_limit];
    for (;;) {
        auto n = receive_frame(0, data, sizeof data);
        if (n <= 0) break;
        Vector768 output{};
        try {
            check(size_t(n) < sizeof data, "Gallery request too large");
            const std::string input(data, size_t(n));
            check(input.find('\0') == input.npos, "Invalid embedding request");
            output = engine.encode(input);
        } catch (const InvalidGalleryImage& e) {
            std::cerr << "Gallery image rejected: " << e.what() << '\n';
            if (send_frame(0, "I", 1) != 1) break;
            continue;
        } catch (const std::exception& e) {
            std::cerr << "Gallery embedding failed: " << e.what() << '\n';
            if (send_frame(0, "!", 1) != 1) break;
            continue;
        }
        if (send_frame(0, output.data(), sizeof output) != sizeof output) break;
    }
    return 0;
}
#endif

Embedder::~Embedder() { close(); }
void Embedder::close() {
    if (fd < 0)
        return;
    ::close(fd);
    fd = -1;
    const auto child = std::exchange(pid, -1);
    if (child <= 0) return;
    for (int i = 0; i < 100; ++i) {
        auto rc = ::waitpid(child, nullptr, WNOHANG);
        if (rc == child || (rc < 0 && errno != EINTR))
            return;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ::kill(child, SIGKILL);
    while (::waitpid(child, nullptr, 0) < 0 && errno == EINTR) {
    }
}
Vector768 Embedder::encode(const fs::path& models, std::string mode, std::string input) {
    check(!input.empty() && input.size() < packet_limit && input.find('\0') == input.npos,
          "Invalid embedding request");
    if (fd < 0) {
        int pair[2];
        check(!::socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, pair), "Gallery socket failed");
        std::string exe = "/proc/self/exe", cmd = "gallery-worker", dir = models.string();
        char* args[] = {exe.data(), cmd.data(), dir.data(), mode.data(), nullptr};
        posix_spawn_file_actions_t actions;
        int rc = posix_spawn_file_actions_init(&actions);
        if (!rc) {
            rc = posix_spawn_file_actions_adddup2(&actions, pair[1], 0);
            if (!rc)
                rc = posix_spawn_file_actions_addclosefrom_np(&actions, 3);
            if (!rc)
                rc = posix_spawn(&pid, exe.c_str(), &actions, nullptr, args, environ);
            posix_spawn_file_actions_destroy(&actions);
        }
        ::close(pair[1]);
        if (rc) {
            ::close(pair[0]);
            throw std::runtime_error("Cannot launch gallery worker");
        }
        fd = pair[0];
        timeval limit{embedding_timeout_seconds(mode), 0};
        if (::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof limit) ||
            ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &limit, sizeof limit)) {
            close();
            throw std::runtime_error("Cannot bound embedding I/O");
        }
    }
    Vector768 v{};
    auto n = send_frame(fd, input.data(), input.size()) == ssize_t(input.size())
                 ? receive_frame(fd, v.data(), sizeof v) : -1;
    if (n == 1 && *reinterpret_cast<const char*>(v.data()) == 'I')
        throw InvalidGalleryImage("Invalid gallery image");
    if (n == 1 && *reinterpret_cast<const char*>(v.data()) == '!')
        throw std::runtime_error("Embedding request rejected");
    if (n != sizeof v) {
        close();
        throw std::runtime_error("Embedding worker failed");
    }
    return v;
}
} // namespace xe2::imagegen
