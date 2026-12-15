// SPDX-License-Identifier: Apache-2.0
#include "tokenizer.hpp"
#include "imagegen/verified.hpp"
#include "json_mini.hpp"
#include "sha256.hpp"
#include <unicode/normalizer2.h>
#include <unicode/utf8.h>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <mutex>
#include <unordered_map>

namespace xe2::imagegen::anima {
namespace {
// Unigram Viterbi on the pinned T5 vocabulary. Keep each word's leading
// metaspace, use a single unknown ID for adjacent unmatched code points.
class Unigram {
    struct Piece {
        int id;
        double score;
    };
    std::unordered_map<std::string_view, Piece> vocab;
    std::vector<std::string> strings;
    size_t longest = 0;
    double floor = 0;

    void word(std::string_view input, std::vector<int64_t>& out) const {
        struct Path {
            double score = -INFINITY;
            size_t prev = 0;
            int id = -1;
        };
        std::vector<Path> paths(input.size() + 1);
        paths.front().score = 0;
        for (size_t i = 0; i < input.size();) {
            size_t next = i;
            UChar32 c;
            U8_NEXT(input.data(), next, input.size(), c);
            if (c < 0)
                throw std::invalid_argument("Invalid UTF-8 prompt");
            bool single = false;
            for (size_t j = next; j <= std::min(input.size(), i + longest); ++j) {
                auto p = vocab.find(input.substr(i, j - i));
                if (p == vocab.end())
                    continue;
                if (j == next)
                    single = true;
                double score = paths[i].score + p->second.score;
                if (score > paths[j].score)
                    paths[j] = {score, i, p->second.id};
            }
            if (!single && paths[i].score + floor > paths[next].score)
                paths[next] = {paths[i].score + floor, i, 2};
            i = next;
        }
        size_t first = out.size();
        for (size_t i = input.size(); i; i = paths[i].prev)
            if (paths[i].id != 2 || out.size() == first || out.back() != 2)
                out.push_back(paths[i].id);
        std::reverse(out.begin() + first, out.end());
    }

  public:
    explicit Unigram(const std::filesystem::path& file) {
        std::ifstream in(file, std::ios::binary);
        std::string text(2424256, 0);
        const auto* bytes = reinterpret_cast<const uint8_t*>(text.data());
        if (!in.read(text.data(), text.size()) || in.peek() != EOF ||
            sha256_hex(sha256_bytes({bytes, text.size()})) !=
                "6cd1badb7467cdab971403bbeb1945070ca385652385a2b6549f672b08089dfc")
            throw std::runtime_error("Expected the pinned T5 tokenizer in tokenizer/t5.json");
        auto doc = JsonParser::parse_document(text, true);
        const auto& pieces = doc.at("model").at("vocab").arr;
        strings.reserve(pieces.size());
        for (auto& piece : pieces) {
            const int id = int(strings.size());
            strings.push_back(piece.arr.at(0).as_str());
            const double score = piece.arr.at(1).num;
            vocab.emplace(strings.back(), Piece{id, score});
            longest = std::max(longest, strings.back().size());
            floor = std::min(floor, score - 10);
        }
    }
    void encode(std::string_view text, std::vector<int64_t>& ids) const {
        UErrorCode status = U_ZERO_ERROR;
        auto* nfkc = icu::Normalizer2::getNFKCInstance(status);
        icu::UnicodeString normalized;
        if (nfkc)
            nfkc->normalize(icu::UnicodeString::fromUTF8(text), normalized, status);
        if (!nfkc || U_FAILURE(status))
            throw std::runtime_error("T5 normalization failed");
        std::string piece;
        auto flush = [&] {
            if (piece.empty())
                return;
            word(piece, ids);
            piece.clear();
        };
        for (int i = 0; i < normalized.length();) {
            UChar32 c = normalized.char32At(i);
            i += U16_LENGTH(c);
            if (u_isUWhiteSpace(c) || c == 0x2581) {
                flush();
                continue;
            }
            if (u_iscntrl(c))
                continue;
            if (piece.empty())
                piece = "▁";
            icu::UnicodeString(c).toUTF8String(piece);
        }
        flush();
    }
};

std::shared_ptr<const Unigram> tokenizer(const std::filesystem::path& file) {
    static std::mutex guard;
    static std::string version;
    static std::shared_ptr<const Unigram> cached;
    std::lock_guard lock(guard);
    auto key = file_version(file);
    if (!cached || version != key) {
        cached = std::make_shared<Unigram>(file);
        version = key;
    }
    return cached;
}

// Match weighted prompt segments independently on both token streams.
// Only the adapter's output is multiplied by the per-token strength.
void segments(const PromptTokenizer& encoder, const Unigram& t5, Conditioning& result, std::string_view text,
              float weight = 1, int depth = 0) {
    if (depth > 32 || !std::isfinite(weight))
        throw std::invalid_argument("Invalid prompt weight nesting");
    auto emit = [&](std::string_view part) {
        if (part.empty())
            return;
        std::string plain;
        for (size_t i = 0; i < part.size(); ++i) {
            if (part[i] == '\\' && i + 1 < part.size() && (part[i + 1] == '(' || part[i + 1] == ')'))
                ++i;
            plain.push_back(part[i]);
        }
        auto ids = encoder.encode_raw(plain);
        result.qwen.insert(result.qwen.end(), ids.begin(), ids.end());
        t5.encode(plain, result.t5);
        result.weights.resize(result.t5.size(), weight);
    };
    size_t start = 0, group = 0;
    int level = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\\' && i + 1 < text.size() && (text[i + 1] == '(' || text[i + 1] == ')')) {
            ++i;
            continue;
        }
        if (text[i] == '(' && level++ == 0)
            group = i;
        if (text[i] != ')' || !level || --level)
            continue;
        emit(text.substr(start, group - start));
        auto inner = text.substr(group + 1, i - group - 1);
        auto colon = inner.rfind(':');
        float scale = weight * 1.1f;
        if (colon != inner.npos && colon > 0) {
            auto value = inner.substr(colon + 1);
            float strength;
            auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), strength);
            if (ec == std::errc{} && end == value.data() + value.size()) {
                scale = strength;
                inner = inner.substr(0, colon);
            }
        }
        segments(encoder, t5, result, inner, scale, depth + 1);
        start = i + 1;
    }
    emit(text.substr(start));
}
} // namespace

Conditioning tokenize(const PromptTokenizer& encoder, const std::filesystem::path& file, const std::string& text) {
    if (text.size() > 65536)
        throw std::invalid_argument("Anima prompt is too long");
    Conditioning result;
    segments(encoder, *tokenizer(file), result, text);
    if (result.qwen.empty())
        result.qwen.push_back(151643);
    result.t5.push_back(1);
    result.weights.push_back(1);
    if (result.qwen.size() > 2048 || result.t5.size() > 2048)
        throw std::invalid_argument("Anima supports up to 2048 tokens per stream");
    return result;
}
} // namespace xe2::imagegen::anima
