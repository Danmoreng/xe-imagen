// SPDX-License-Identifier: Apache-2.0
// Stand in for gallery-worker after Embedder re-execs /proc/self/exe.
// No weights or GPU are needed for the real parent-side IPC and teardown.
#include "imagegen/embedding.hpp"
#include <cassert>
#include <cerrno>
#include <stdexcept>
#include <string_view>
#include <sys/socket.h>
#include <sys/wait.h>

using namespace xe2::imagegen;

int main(int argc, char** argv) {
    if (argc > 1) {
        assert(argc == 4 && std::string_view(argv[1]) == "gallery-worker");
        char packet[64];
        Vector768 result{};
        result[0] = 1;
        for (;;) {
            auto n = ::recv(0, packet, sizeof packet, 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return n == 0 ? 0 : 1;
            const std::string_view request(packet, size_t(n));
            if (request == "invalid-image") { assert(::send(0, "I", 1, MSG_NOSIGNAL) == 1); continue; }
            if (request == "reject") assert(::send(0, "!", 1, MSG_NOSIGNAL) == 1);
            else if (request == "short") assert(::send(0, "xx", 2, MSG_NOSIGNAL) == 2);
            else assert(::send(0, result.data(), sizeof result, MSG_NOSIGNAL) == sizeof result);
        }
    }
    Embedder e;
    static_assert(embedding_timeout_seconds("cpu") == 120);
    static_assert(embedding_timeout_seconds("b70") == 30 && embedding_timeout_seconds("query") == 30);
    auto encode = [&](const char* text) { return e.encode(".", "cpu", text); };
    assert(encode("first")[0] == 1);
    try { encode("invalid-image"); assert(false); } catch (const InvalidGalleryImage&) {}
    try { encode("reject"); assert(false); } catch (const std::runtime_error&) {}
    assert(encode("retry")[0] == 1);
    try { encode("short"); assert(false); } catch (const std::runtime_error&) {}
    assert(encode("restart")[0] == 1);
    e.close();
    e.close();
    assert(::waitpid(-1, nullptr, WNOHANG) == -1 && errno == ECHILD);
}
