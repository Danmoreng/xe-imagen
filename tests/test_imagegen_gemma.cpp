// SPDX-License-Identifier: Apache-2.0
#include "imagegen/gemma/engine.hpp"
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <limits>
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
// IPC and fixture setup must run even in standalone NDEBUG builds.
#define CHECK(expr)                                                                                          \
    do {                                                                                                     \
        if (!(expr)) {                                                                                       \
            std::fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #expr);                           \
            std::abort();                                                                                    \
        }                                                                                                    \
    } while (false)
void malformed(const fs::path &path) {
    auto invalid = [&](std::string bytes) {
        std::ofstream(path, std::ios::binary).write(bytes.data(), bytes.size());
        try {
            Model m(path, true);
            CHECK(false);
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
void cpu_tiles() {
    auto ref = cpu(CpuIsa::portable), op = cpu();
    uint32_t seed = 42;
    auto data = [&](int n) {
        std::vector<float> x(n);
        for (auto &v : x) {
            seed = 1664525u * seed + 1013904223u;
            v = (int(seed >> 16) - 32768) / 131072.f;
        }
        return x;
    };
    auto close = [](const auto &a, const auto &b) {
        for (size_t i = 0; i < a.size(); ++i)
            CHECK(std::abs(a[i] - b[i]) < 1e-5f);
    };
    // Distinct, exactly representable sums expose lane swaps in the BF16
    // reduction. Include each possible row tail after the first full tile.
    std::vector<uint16_t> matrix(8 * 96);
    for (size_t i = 0; i < matrix.size(); ++i)
        matrix[i] = uint16_t(std::bit_cast<uint32_t>(float(int(i % 11) - 5)) >> 16);
    Tensor weights{matrix.data(), {96, 8}, true};
    auto input = data(7 * 96);
    for (auto &x : input)
        x = std::round(x * 32);
    for (int rows = 1; rows <= 7; ++rows) {
        std::vector<float> a(rows * 8), b(a.size());
        ref->linear(a.data(), input.data(), weights, rows);
        for (auto isa : {CpuIsa::avx2, CpuIsa::avx512, CpuIsa::automatic}) {
            cpu(isa)->linear(b.data(), input.data(), weights, rows);
            CHECK(a == b);
        }
    }
    // Check fused and individual projections, including a partial column panel.
    auto z = data(67 * 96);
    std::vector<float> y(67 * 8), qkv(67 * 8), other(67 * 4), small(67 * 4);
    Tensor narrow{matrix.data(), {96, 4}, true};
    op->linear(y.data(), z.data(), weights, 67);
    op->linear(small.data(), z.data(), narrow, 67);
    op->project(z.data(), 67, {{qkv.data(), weights}, {other.data(), narrow}});
    CHECK(qkv == y && other == small);
    // Exercise panel padding, incomplete batches, GQA and both ends of the local window.
    for (auto [d, n, kv] :
         {std::array{256, 537, 2}, std::array{512, 80, 1}, std::array{64, 67, 4}, std::array{64, 64, 4}}) {
        int heads = 4;
        auto q = data(n * heads * d), k = data(n * kv * d), v = data(n * kv * d);
        // Include probabilities that underflow after subtracting the peak.
        q[0] = 32;
        k[0] = -64;
        std::vector<float> a(q.size()), b(q.size());
        ref->attention(a.data(), q.data(), k.data(), v.data(), n, heads, d, kv);
        op->attention(b.data(), q.data(), k.data(), v.data(), n, heads, d, kv);
        close(a, b);
        if (d == 256) {
            v[513 * kv * d] = INFINITY;
            op->attention(b.data(), q.data(), k.data(), v.data(), n, heads, d, kv);
            CHECK(std::isfinite(b[0]));
        }
    }
    // Same sequence length and grid, different head dimension.
    auto rotary = data(8 * 128), reference = rotary;
    op->rotate(rotary.data(), 8, 1, 64, 2);
    rotary = reference;
    op->rotate(rotary.data(), 8, 1, 128, 2);
    ref->rotate(reference.data(), 8, 1, 128, 2);
    CHECK(rotary == reference);
    // GELU rounds through binary16 except for the original FP32 saturation branches.
    auto gates = data(512 * 16), factor = data(512 * 19);
    for (auto &g : gates)
        g *= 48;
    gates[0] = 9.999f;
    gates[1] = -9.999f;
    gates[2] = 10.001f;
    gates[3] = -10.001f;
    auto expected = gates;
    ref->gate(expected.data(), factor.data(), 512, 16, 19);
    op->gate(gates.data(), factor.data(), 512, 16, 19);
    for (size_t j = 0; j < gates.size(); j++)
        CHECK(std::bit_cast<uint32_t>(gates[j]) == std::bit_cast<uint32_t>(expected[j]));
    std::vector<float> edge(32, 1), unit(32, 1);
    edge[0] = -9.999f;
    edge[1] = -10.f;
    edge[16] = INFINITY;
    edge[17] = -INFINITY;
    edge[18] = std::numeric_limits<float>::quiet_NaN();
    edge[31] = 100000.f;
    op->gate(edge.data(), unit.data(), 1, 32, 32);
    CHECK(edge[0] == 0 && std::signbit(edge[0]) && edge[1] == 0 && !std::signbit(edge[1]));
    CHECK(edge[16] == INFINITY && edge[17] == 0 && std::isnan(edge[18]) && edge[31] == 100000.f);

    auto w = data(768 * 768), x = data(9 * 768);
    std::vector<float> pos((10240 + 3) * 768), a(x.size()), b(x.size());
    pos[768] = 1;
    pos[(10240 + 2) * 768 + 3] = -1;
    Tensor filter{w.data(), {768, 768}, false}, positions{pos.data(), {768, 10240, 2}, false};
    for (int side : {3, 2, 1}) {
        ref->patches(a.data(), x.data(), filter, positions, side, side);
        op->patches(b.data(), x.data(), filter, positions, side, side);
        close(a, b);
    }
}
void operations() {
    auto op = cpu();
    std::vector<uint16_t> weights(4 * 32, 0x3f80);
    Tensor w{weights.data(), {32, 4}, true};
    std::vector<float> x(5 * 32, 1.5f), y(5 * 4), z(5 * 4);
    op->linear(y.data(), x.data(), w, 5);
    cpu(CpuIsa::portable)->linear(z.data(), x.data(), w, 5);
    CHECK(y == z && y == std::vector<float>(20, 48));
    try {
        op->linear(y.data(), x.data(), Tensor{weights.data(), {31, 4}, true}, 5);
        CHECK(false);
    } catch (const std::runtime_error &) {
    }
    op->norm(y.data(), y.data(), 5, 4, nullptr, z.data(), 2);
    CHECK(y == std::vector<float>(20, 98));
    float gates[] = {0, 12, -11, 11}, factors[] = {1, 2, 9, 4, 5, 9};
    op->gate(gates, factors, 2, 2, 3);
    CHECK(gates[0] == 0 && gates[1] == 24 && gates[2] == 0 && gates[3] == 55);
    auto table = rope_table(4, 64, 2);
    CHECK(table[0] == 1 && table[1] == 0 && table[64] == std::cos(1.f) && table[96] == 1 &&
          table[160] == std::cos(1.f));
    // Two KV heads shared between four queries. The last row is visible from
    // row 1 (distance 512), masked from row 0, and visible to all global heads.
    for (int d : {256, 512}) {
        int n = 514;
        std::vector<float> q(n * 4 * d), k(n * 2 * d), v(k.size()), out(q.size());
        v[(n - 1) * 2 * d] = 514;
        v[(n - 1) * 2 * d + d] = 1028;
        op->attention(out.data(), q.data(), k.data(), v.data(), n, 4, d, 2);
        CHECK(std::abs(out[0] - (d == 256 ? 0.f : 1.f)) < 1e-5);
        CHECK(std::abs(out[5 * d] - 1) < 1e-5 && std::abs(out[6 * d] - 2) < 1e-5);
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
    CHECK(png_image_write_to_file(&png, file.c_str(), 0, data.data(), 0, nullptr));
    png_image_free(&png);
    auto image = preprocess(file);
    CHECK(image.cols == 27 && image.rows == 27 && image.patches.size() == 729 * 768);
    CHECK(image.patches[0] == -1 && image.patches[256] == -1);
}
// Optional integration with the packaged worker. Never acquire a device in CTest.
void parity(const char *exe, const char *dir, const char *mode, const std::string &input,
            const float *reference, double limit) {
    int pair[2];
    CHECK(!socketpair(AF_UNIX, SOCK_SEQPACKET, 0, pair));
    auto child = fork();
    CHECK(child >= 0);
    if (!child) {
        close(pair[0]);
        dup2(pair[1], 0);
        close(pair[1]);
        execl(exe, exe, "gallery-worker", dir, mode, nullptr);
        _exit(127);
    }
    close(pair[1]);
    timeval timeout{embedding_timeout_seconds(mode), 0};
    CHECK(!setsockopt(pair[0], SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout));
    Vector768 v{};
    for (int i = 0; i < 2; i++) {
        CHECK(send(pair[0], input.data(), input.size(), MSG_NOSIGNAL) == ssize_t(input.size()));
        CHECK(recv(pair[0], v.data(), sizeof v, MSG_TRUNC) == sizeof v);
        CHECK(std::abs(std::inner_product(v.begin(), v.end(), v.begin(), 0.) - 1) < 2e-6);
        CHECK(std::inner_product(v.begin(), v.end(), reference, 0.) >= limit);
    }
    close(pair[0]);
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child && status == 0);
}
#include "fixtures/gemma.inc"
} // namespace
int main(int argc, char **argv) {
    char temp[] = "/tmp/xe-gemma-XXXXXX";
    CHECK(mkdtemp(temp));
    fs::path dir = temp;
    malformed(dir / "bad");
    fixture(dir / "image.png");
    if (argc > 1) {
        CHECK(argc == 4);
        Model m(fs::path(argv[2]) / "embeddinggemma-2-BF16.gguf", false);
        CHECK((m.tokenize("cat") ==
               std::vector<int>{2, 8071, 236787, 3927, 1354, 1109, 7609, 236787, 5866, 1}));
        CHECK((m.tokenize("<bos><|image><eos>") == std::vector<int>{2, 8071, 236787, 3927, 1354, 1109, 7609,
                                                                    236787, 655, 46757, 1798, 236909, 3304,
                                                                    1798, 211827, 236813, 1}));
        std::string long_text;
        for (int i = 0; i < 1014; i++)
            long_text += " a";
        CHECK(m.tokenize(long_text).size() == 1024);
        try {
            m.tokenize(long_text + " a");
            CHECK(false);
        } catch (const std::runtime_error &) {
        }
        bool gpu = std::string_view(argv[3]) == "b70";
        CHECK(gpu || std::string_view(argv[3]) == "cpu");
        parity(argv[1], argv[2], gpu ? "query-b70" : "query", "cat", cat, 0.9999);
        parity(argv[1], argv[2], argv[3], (dir / "image.png").string(), pattern, 0.999);
    }
    operations();
    cpu_tiles();
    fs::remove_all(dir);
}
