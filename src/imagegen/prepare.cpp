// SPDX-License-Identifier: Apache-2.0
#include "server.hpp"
#include "file_io.hpp"
#include "sha256.hpp"
#include <bit>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sys/stat.h>
#include <unistd.h>

namespace xe2::imagegen {
namespace {
namespace fs = std::filesystem;
using namespace std::string_literals;

std::string read_asset(const fs::path& path) {
    auto n = fs::file_size(path);
    if (!n || n > 16u << 20)
        throw std::runtime_error("Invalid asset size");
    std::string data(n, '\0');
    if (!std::ifstream(path, std::ios::binary).read(data.data(), n))
        throw std::runtime_error("Cannot read " + path.string());
    return data;
}

std::string_view after(std::string_view text, std::string_view marker) {
    auto pos = text.find(marker);
    if (pos == text.npos)
        throw std::runtime_error("Unexpected ComfyUI source layout");
    return text.substr(pos + marker.size());
}

// Only decode the escapes used in the three pinned, single-line literals.
// No source from the reference checkout is ever executed.
std::string literal(std::string_view source, const std::string& field) {
    auto input = after(source, "\nMAGIC_PROMPT_" + field + " = '");
    std::string result;
    for (size_t i = 0; i < input.size(); ++i) {
        char c = input[i];
        if (c == '\'')
            return result;
        if (c == '\n')
            break;
        if (c == '\\') {
            c = input.at(++i);
            if (c == 'n')
                c = '\n';
            else if (c != '\\' && c != '\'')
                break;
        }
        result.push_back(c);
    }
    throw std::runtime_error("Unexpected Magic Prompt literal");
}

void publish(const fs::path& path, const std::string& data) {
    if (fs::exists(path)) {
        if (fs::is_symlink(path) || read_asset(path) != data)
            throw std::runtime_error("Refusing to overwrite " + path.string());
        return;
    }
    auto tmp = path.string() + ".tmp.XXXXXX";
    int fd = ::mkostemp(tmp.data(), O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("Cannot create temporary asset");
    const bool ok = write_all_fd(fd, data.data(), data.size()) && !::fsync(fd);
    if (::close(fd) || !ok) {
        ::unlink(tmp.c_str());
        throw std::runtime_error("Cannot write " + path.string());
    }
    if (::renameat2(AT_FDCWD, tmp.c_str(), AT_FDCWD, path.c_str(), RENAME_NOREPLACE)) {
        const auto err = errno;
        ::unlink(tmp.c_str());
        if (err == EEXIST && !fs::is_symlink(path) && read_asset(path) == data) return;
        throw std::system_error(err, std::generic_category(), "Cannot publish asset");
    }
}
} // namespace

int prepare_assets(const fs::path& manifest, const fs::path& comfy) {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    const auto base = fs::canonical(manifest).parent_path();
    for (auto p = base; p != p.root_path(); p = p.parent_path())
        if (fs::is_regular_file(p / ".git") || fs::exists(p / ".git/HEAD"))
            throw std::runtime_error("Keep model assets outside Git");
    const auto formats = read_asset(comfy / "comfy/latent_formats.py");
    const auto cls = after(formats, "class Ideogram46(");
    std::string data;
    for (auto field : {"scale", "shift"}) {
        auto body = after(cls, "self."s + field + " = torch.tensor([");
        auto values = nlohmann::json::parse("[" + std::string(body.substr(0, body.find(']'))) + "]");
        if (!values.is_array() || values.size() != 128)
            throw std::runtime_error("Unexpected latent format");
        for (auto& number : values) {
            float v = number.get<double>();
            data.append(reinterpret_cast<const char*>(&v), sizeof v);
        }
    }
    const auto source = read_asset(comfy / "comfy_extras/nodes_ideogram4.py");
    nlohmann::ordered_json prompts = {{"brief", literal(source, "T2I_BRIEF")},
                                      {"caption", literal(source, "T2I_CAPTION")},
                                      {"edit", literal(source, "EDIT")}};
    const auto dir = comfy / "comfy/text_encoders/qwen25_tokenizer";
    struct Asset {
        std::string file, bytes, digest;
    };
    const Asset assets[]{
        {"t5.json", read_asset(comfy / "comfy/text_encoders/t5_tokenizer/tokenizer.json"),
         "6cd1badb7467cdab971403bbeb1945070ca385652385a2b6549f672b08089dfc"},
        {"ideogram46-format.f32", data, "8630d5371e6931f94f21b8ca9f5e5b248fa00571354ae04f6408bfc1e32cd2fb"},
        {"ideogram46-magic.json", prompts.dump(),
         "67143fee2a4cf7bbd2936c00887ebe9d6857af0941cf5da1a7f012e8be23c334"},
        {"merges.txt", read_asset(dir / "merges.txt"),
         "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"},
        {"tokenizer_config.json", read_asset(dir / "tokenizer_config.json"),
         "49292bd4a58a43382bf01311bc3ed7a151a7f16fe07d155e900ea1af281555db"},
        {"vocab.json", read_asset(dir / "vocab.json"),
         "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"}};
    for (auto& a : assets)
        if (sha256_hex(sha256_bytes({reinterpret_cast<const uint8_t*>(a.bytes.data()), a.bytes.size()})) !=
            a.digest)
            throw std::runtime_error("Unexpected " + a.file + ", check the pinned ComfyUI revision");
    const auto dest = base / "tokenizer";
    if ((::mkdir(dest.c_str(), 0700) && errno != EEXIST) || fs::is_symlink(dest) || !fs::is_directory(dest))
        throw std::runtime_error("Expected a local tokenizer directory");
    for (auto& a : assets) {
        publish(dest / a.file, a.bytes);
        std::cout << a.digest << ' ' << a.file << '\n';
    }
    return 0;
}
} // namespace xe2::imagegen
