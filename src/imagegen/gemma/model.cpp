// SPDX-License-Identifier: Apache-2.0
#include "model.hpp"
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <queue>
#include <unordered_set>
#include <algorithm>
#include <unicode/utf8.h>

namespace xe2::imagegen::gemma {
Mapping::Mapping(const std::filesystem::path &path) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    require(fd >= 0, "Cannot open Gemma weights");
    struct stat st{};
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 24 || st.st_size > (1LL << 30)) {
        close(fd);
        throw std::runtime_error("Invalid Gemma file size");
    }
    size = st.st_size;
    data = static_cast<const char *>(mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0));
    close(fd);
    require(data != MAP_FAILED, "Cannot map Gemma weights");
}
Mapping::~Mapping() { munmap(const_cast<char *>(data), size); }
namespace {
struct Reader {
    const Mapping &file;
    size_t pos = 0;
    const char *take(size_t n) {
        require(n <= file.size - pos, "Truncated GGUF");
        auto p = file.data + pos;
        pos += n;
        return p;
    }
    template <typename T> T read() {
        T x;
        std::memcpy(&x, take(sizeof x), sizeof x);
        return x;
    }
    std::string_view str() {
        auto n = read<uint64_t>();
        require(n <= 1 << 20, "Oversized GGUF string");
        return {take(n), size_t(n)};
    }
};
} // namespace
Model::Model(const std::filesystem::path &path, bool vision) : file(path) {
    static_assert(std::endian::native == std::endian::little);
    Reader r{file};
    require(std::memcmp(r.take(4), "GGUF", 4) == 0 && r.read<uint32_t>() == 3, "Expected GGUF v3");
    auto nt = r.read<uint64_t>(), nk = r.read<uint64_t>();
    require(nt == (vision ? 963 : 413) && nk <= 128, "Unexpected GGUF counts");
    std::unordered_set<std::string_view> keys;
    bool architecture = false, gemma4 = false;
    for (size_t i = 0; i < nk; i++) {
        auto key = r.str();
        require(keys.insert(key).second, "Duplicate GGUF key");
        auto type = r.read<uint32_t>();
        bool array = type == 9;
        if (array)
            type = r.read<uint32_t>();
        auto count = array ? r.read<uint64_t>() : 1;
        constexpr size_t widths[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        require(type < std::size(widths) && type != 9 && count <= 600000, "Invalid GGUF field");
        if (type == 8) {
            auto *map = key == "tokenizer.ggml.tokens"   ? &tokens
                        : key == "tokenizer.ggml.merges" ? &merges
                                                         : nullptr;
            if (map) {
                require(array && count == (map == &tokens ? 262144 : 514906), "Invalid Gemma vocabulary");
                map->reserve(count);
            }
            for (size_t j = 0; j < count; j++) {
                auto s = r.str();
                if (map)
                    map->emplace(s, int(j));
                if (key == (vision ? "clip.vision.projector_type" : "general.architecture"))
                    architecture = !array && s == (vision ? "gemma4v" : "gemma-embedding2");
                if (key == "tokenizer.ggml.model")
                    gemma4 = !array && s == "gemma4";
            }
        } else {
            auto p = r.take(widths[type] * count);
            if (key == "general.alignment")
                require(!array && type == 4 && std::memcmp(p, "\x20\0\0\0", 4) == 0,
                        "Invalid GGUF alignment");
        }
    }
    require(architecture, "Unexpected Gemma architecture");
    if (!vision) {
        auto id = [&](std::string_view token) {
            auto it = tokens.find(token);
            require(it != tokens.end(), "Missing required Gemma token");
            return it->second;
        };
        require(gemma4 && tokens.size() == 262144 && merges.size() >= 500000 && id("<bos>") == 2 &&
                    id("<eos>") == 1 && id("<|image>") == 255999 && id("<image|>") == 258882,
                "Unexpected Gemma metadata");
        constexpr auto hex = "0123456789ABCDEF";
        for (int c = 0; c < 256; ++c) {
            char key[] = "<0x00>";
            key[3] = hex[c >> 4];
            key[4] = hex[c & 15];
            bytes[c] = id(key);
        }
    }
    struct Entry {
        std::string name;
        std::vector<uint64_t> shape;
        bool bf;
        size_t offset, bytes;
    };
    std::vector<Entry> entries;
    for (size_t i = 0; i < nt; i++) {
        auto name = r.str();
        auto dims = r.read<uint32_t>();
        require(name.size() <= 128 && dims > 0 && dims <= 4, "Invalid GGUF tensor");
        size_t n = 1;
        std::vector<uint64_t> shape;
        for (unsigned d = 0; d < dims; d++) {
            auto dim = r.read<uint64_t>();
            require(dim && dim <= file.size / n, "Invalid GGUF shape");
            n *= dim;
            shape.push_back(dim);
        }
        auto type = r.read<uint32_t>();
        auto off = r.read<uint64_t>();
        require((type == 0 || type == 30) && off % 32 == 0, "Invalid GGUF type or offset");
        entries.push_back({std::string(name), shape, type == 30, off, n * (type == 30 ? 2 : 4)});
    }
    auto base = (r.pos + 31) & ~size_t(31);
    std::sort(entries.begin(), entries.end(), [](auto &a, auto &b) { return a.offset < b.offset; });
    size_t end = 0;
    for (auto &e : entries) {
        require(base <= file.size && e.offset >= end && e.offset <= file.size - base &&
                    e.bytes <= file.size - base - e.offset,
                "Invalid GGUF extent");
        end = e.offset + e.bytes;
        require(tensors.emplace(e.name, Tensor{file.data + base + e.offset, e.shape, e.bf}).second,
                "Duplicate tensor");
    }
}
const Tensor &Model::get(const std::string &name, std::initializer_list<uint64_t> shape, bool bf) const {
    auto it = tensors.find(name);
    if (it == tensors.end() || it->second.bf16 != bf ||
        !std::equal(shape.begin(), shape.end(), it->second.shape.begin(), it->second.shape.end()))
        throw std::runtime_error("Unexpected Gemma tensor " + name);
    return it->second;
}

// Gemma4 BPE merges across spaces. Only runs of newlines are separate.
std::vector<int> Model::tokenize(const std::string &input) const {
    require(input.size() < 8192, "Search query too long");
    std::string s;
    for (char c : "task: search result | query: " + input) {
        if (c == ' ')
            s += "▁";
        else
            s += c;
    }
    std::vector<int> ids{2};
    auto emit = [&](std::string_view piece) {
        if (auto it = tokens.find(piece); it != tokens.end())
            ids.push_back(it->second);
        else
            for (unsigned char c : piece)
                ids.push_back(bytes[c]);
        require(ids.size() < 1024, "Search query too long");
    };
    for (size_t start = 0, stop; start < s.size(); start = stop) {
        bool newline = s[start] == '\n';
        stop = newline ? s.find_first_not_of('\n', start) : s.find('\n', start);
        stop = std::min(stop, s.size());
        std::string_view word(s.data() + start, stop - start);
        if (newline && tokens.contains(word)) {
            emit(word);
            continue;
        }
        struct Piece {
            int prev, next;
            std::string_view text;
        };
        std::vector<Piece> a;
        for (int pos = 0; pos < int(word.size());) {
            int begin = pos;
            UChar32 cp;
            U8_NEXT(reinterpret_cast<const uint8_t *>(word.data()), pos, int(word.size()), cp);
            require(cp >= 0, "Invalid UTF-8 search");
            int i = int(a.size());
            a.push_back({i - 1, i + 1, word.substr(begin, pos - begin)});
        }
        using Pair = std::tuple<int, int, size_t>;
        std::priority_queue<Pair, std::vector<Pair>, std::greater<>> queue;
        auto schedule = [&](int i) {
            if (i < 0 || a[i].next >= int(a.size()))
                return;
            auto left = a[i].text, right = a[a[i].next].text;
            auto it = merges.find(std::string(left) + " " + std::string(right));
            if (it != merges.end())
                queue.emplace(it->second, i, left.size() + right.size());
        };
        for (int i = 0; i < int(a.size()); i++)
            schedule(i);
        while (!queue.empty()) {
            auto [rank, i, n] = queue.top();
            queue.pop();
            auto &l = a[i];
            if (l.text.empty() || l.next >= int(a.size()))
                continue;
            auto &b = a[l.next];
            if (l.text.size() + b.text.size() != n)
                continue;
            l.text = {l.text.data(), n};
            b.text = {};
            l.next = b.next;
            if (l.next < int(a.size()))
                a[l.next].prev = i;
            schedule(l.prev);
            schedule(i);
        }
        for (auto &p : a)
            if (!p.text.empty())
                emit(p.text);
    }
    ids.push_back(1);
    return ids;
}
} // namespace xe2::imagegen::gemma
