// SPDX-License-Identifier: Apache-2.0
#include "imagegen/gemma/engine.hpp"
#include <cassert>
#include <cmath>
#include <fstream>
#include <numeric>
#include <png.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace xe2::imagegen;
using namespace xe2::imagegen::gemma;
namespace {
void malformed(const fs::path &path) {
    auto invalid = [&](std::string bytes) {
        std::ofstream(path, std::ios::binary).write(bytes.data(), bytes.size());
        try {
            Model m(path, true);
            assert(false);
        } catch (const std::runtime_error &) {
        }
    };
    invalid("GGUF");
    std::string buf = "GGUF";
    auto put = [&](auto n) { buf.append(reinterpret_cast<const char *>(&n), sizeof n); };
    put(3u);
    put(963ull);
    put(1ull);
    auto key = [&](std::string_view s) {
        put(uint64_t(s.size()));
        buf += s;
    };
    key("clip.vision.projector_type");
    put(8u);
    key("gemma4v");
    invalid(buf);
    auto header = buf;
    key("bad");
    put(1u);
    put(UINT64_MAX);
    invalid(buf);
    buf = header;
    for (int i = 0; i < 963; i++) {
        key(std::to_string(i));
        put(1u);
        put(1ull);
        put(0u);
        put(0ull);
    }
    buf.resize(buf.size() + 64);
    invalid(buf); // overlapping tensor storage
}
void operations() {
    auto op = cpu();
    std::vector<uint16_t> weights(4 * 32, 0x3f80);
    Tensor w{weights.data(), {32, 4}, true};
    std::vector<float> x(5 * 32, 1.5f), y(5 * 4), z(5 * 4);
    op->linear(y.data(), x.data(), w, 5);
    cpu(false)->linear(z.data(), x.data(), w, 5);
    assert(y == z && y == std::vector<float>(20, 48));
    try {
        op->linear(y.data(), x.data(), Tensor{weights.data(), {31, 4}, true}, 5);
        assert(false);
    } catch (const std::runtime_error &) {}
    op->norm(y.data(), y.data(), 5, 4, nullptr, z.data(), 2);
    assert(y == std::vector<float>(20, 98));
    float gates[] = {0, 12, -11, 11}, factors[] = {1, 2, 9, 4, 5, 9};
    op->gate(gates, factors, 2, 2, 3);
    assert(gates[0] == 0 && gates[1] == 24 && gates[2] == 0 && gates[3] == 55);
    auto table = rope_table(4, 64, 2);
    assert(table[0] == 1 && table[1] == 0 && table[64] == std::cos(1.f) && table[96] == 1 &&
           table[160] == std::cos(1.f));
    // Two KV heads shared between four queries. The last row is visible from
    // row 1 (distance 512), masked from row 0, and visible to all global heads.
    for (int d : {256, 512}) {
        int n = 514;
        std::vector<float> q(n * 4 * d), k(n * 2 * d), v(k.size()), out(q.size());
        v[(n - 1) * 2 * d] = 514;
        v[(n - 1) * 2 * d + d] = 1028;
        op->attention(out.data(), q.data(), k.data(), v.data(), n, 4, d, 2);
        assert(std::abs(out[0] - (d == 256 ? 0.f : 1.f)) < 1e-5);
        assert(std::abs(out[5 * d] - 1) < 1e-5 && std::abs(out[6 * d] - 2) < 1e-5);
    }
}
void fixture(const fs::path &file) {
    png_image png{};
    png.version = PNG_IMAGE_VERSION;
    png.width = png.height = 384;
    png.format = PNG_FORMAT_RGB;
    std::vector<unsigned char> data(384 * 384 * 3);
    for (int y = 0; y < 384; y++)
        for (int x = 0; x < 384; x++) {
            auto p = &data[3 * (y * 384 + x)];
            p[0] = uint8_t(x);
            p[1] = uint8_t(y);
            p[2] = uint8_t(x * y);
        }
    assert(png_image_write_to_file(&png, file.c_str(), 0, data.data(), 0, nullptr));
    png_image_free(&png);
    auto image = preprocess(file);
    assert(image.cols == 27 && image.rows == 27 && image.patches.size() == 729 * 768);
    assert(image.patches[0] == -1 && image.patches[256] == -1);
}
// Optional integration with the packaged worker. Never acquire a device in CTest.
void parity(const char *exe, const char *dir, const char *mode, const std::string &input,
            const float *reference, double limit) {
    int pair[2];
    assert(!socketpair(AF_UNIX, SOCK_SEQPACKET, 0, pair));
    auto child = fork();
    assert(child >= 0);
    if (!child) {
        close(pair[0]);
        dup2(pair[1], 0);
        close(pair[1]);
        execl(exe, exe, "gallery-worker", dir, mode, nullptr);
        _exit(127);
    }
    close(pair[1]);
    timeval timeout{embedding_timeout_seconds(mode), 0};
    assert(!setsockopt(pair[0], SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout));
    Vector768 v{};
    for (int i = 0; i < 2; i++) {
        assert(send(pair[0], input.data(), input.size(), MSG_NOSIGNAL) == ssize_t(input.size()));
        assert(recv(pair[0], v.data(), sizeof v, MSG_TRUNC) == sizeof v);
        assert(std::abs(std::inner_product(v.begin(), v.end(), v.begin(), 0.) - 1) < 2e-6);
        assert(std::inner_product(v.begin(), v.end(), reference, 0.) >= limit);
    }
    close(pair[0]);
    int status = 0;
    assert(waitpid(child, &status, 0) == child && status == 0);
}
#include "fixtures/gemma.inc"
} // namespace
int main(int argc, char **argv) {
    char temp[] = "/tmp/xe-gemma-XXXXXX";
    assert(mkdtemp(temp));
    fs::path dir = temp;
    malformed(dir / "bad");
    fixture(dir / "image.png");
    if (argc > 1) {
        assert(argc == 4);
        Model m(fs::path(argv[2]) / "embeddinggemma-2-BF16.gguf", false);
        assert((m.tokenize("cat") ==
                std::vector<int>{2, 8071, 236787, 3927, 1354, 1109, 7609, 236787, 5866, 1}));
        assert((m.tokenize("<bos><|image><eos>") == std::vector<int>{2, 8071, 236787, 3927, 1354, 1109, 7609,
                                                                     236787, 655, 46757, 1798, 236909, 3304,
                                                                     1798, 211827, 236813, 1}));
        std::string long_text;
        for (int i = 0; i < 1014; i++)
            long_text += " a";
        assert(m.tokenize(long_text).size() == 1024);
        try {
            m.tokenize(long_text + " a");
            assert(false);
        } catch (const std::runtime_error &) {
        }
        bool gpu = std::string_view(argv[3]) == "b70";
        assert(gpu || std::string_view(argv[3]) == "cpu");
        parity(argv[1], argv[2], gpu ? "query-b70" : "query", "cat", cat, 0.9999);
        parity(argv[1], argv[2], argv[3], (dir / "image.png").string(), pattern, 0.999);
    }
    operations();
    fs::remove_all(dir);
}
