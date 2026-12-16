// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include <charconv>
#include <variant>
#include <utility>
#include <cmath>
#include <cstdint>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

struct JsonVal {
    enum Type { Null, Bool, Number, String, Array, Object };
    using List = std::vector<JsonVal>;
    using Map = std::map<std::string, JsonVal>;
private:
    std::variant<std::monostate, bool, int64_t, uint64_t, double, std::string, List, Map> value;
public:
    JsonVal() = default;
    explicit JsonVal(bool b) : value(b) {}
    explicit JsonVal(int64_t n) : value(n) {}
    explicit JsonVal(uint64_t n) : value(n) {}
    explicit JsonVal(double d) : value(d) {}
    explicit JsonVal(std::string s) : value(std::move(s)) {}
    explicit JsonVal(List items) : value(std::move(items)) {}
    explicit JsonVal(Map items) : value(std::move(items)) {}

    Type type() const {
        constexpr Type types[] = {Null, Bool, Number, Number, Number, String, Array, Object};
        return value.valueless_by_exception() ? Null : types[value.index()];
    }
    const List& arr() const { return std::get<List>(value); }
    List& arr() { return std::get<List>(value); }
    const Map& obj() const { return std::get<Map>(value); }
    Map& obj() { return std::get<Map>(value); }
    bool has(const std::string& k) const { return type() == Object && obj().contains(k); }
    const JsonVal& at(const std::string& k) const {
        if (!has(k)) throw std::runtime_error("JSON missing key: " + k);
        return obj().at(k);
    }
    bool is_int() const { return std::holds_alternative<int64_t>(value); }
    bool is_uint() const { return std::holds_alternative<uint64_t>(value); }
    uint64_t as_uint() const { return std::get<uint64_t>(value); }
    double as_double(double def = 0.0) const {
        if (is_int()) return double(std::get<int64_t>(value));
        if (is_uint()) return double(as_uint());
        if (auto d = std::get_if<double>(&value)) return *d;
        return def;
    }
    int64_t as_int(int64_t def = 0) const {
        if (is_int()) return std::get<int64_t>(value);
        if (auto d = std::get_if<double>(&value); d && *d >= -0x1p63 && *d < 0x1p63)
            return static_cast<int64_t>(*d);
        return def;
    }
    bool as_bool(bool def = false) const { return type() == Bool ? std::get<bool>(value) : def; }
    const std::string& as_str() const {
        if (type() != String) throw std::runtime_error("JSON expected string");
        return std::get<std::string>(value);
    }
    bool is_integral_number() const {
        if (is_int()) return true;
        auto d = std::get_if<double>(&value);
        return d && std::abs(*d) <= 0x1p53 && std::floor(*d) == *d;
    }
    int64_t req_int(const std::string& what) const {
        if (!is_integral_number()) throw std::runtime_error("JSON field '" + what + "' must be an integer");
        return as_int();
    }
};

inline void json_append_utf8(std::string& out, uint32_t cp) {
    // Replace lone UTF-16 surrogates or out-of-range codepoints with U+FFFD
    if ((cp >= 0xD800 && cp <= 0xDFFF) || cp > 0x10FFFF) cp = 0xFFFD;
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

class JsonParser {
    static constexpr int kMaxDepth = 128;

    JsonParser(const char* s, size_t n) : s_(s), n_(n), p_(0) {}
    const char* s_;
    size_t n_, p_ = 0;
    bool unique_fields_ = false, allow_unsigned_ = false;

    void skip_ws() {
        while (p_ < n_ && (s_[p_] == ' ' || s_[p_] == '\n' || s_[p_] == '\r' || s_[p_] == '\t')) ++p_;
    }
    char peek() { skip_ws(); return p_ < n_ ? s_[p_] : '\0'; }

    static uint32_t parse_hex4(const char* ptr) {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = ptr[i];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else throw std::runtime_error("JSON invalid hex digit in \\u escape");
        }
        return v;
    }

    std::string parse_str() {
        skip_ws();
        if (p_ >= n_ || s_[p_] != '"') throw std::runtime_error("JSON expected string");
        ++p_;
        std::string out;
        while (p_ < n_ && s_[p_] != '"') {
            if (s_[p_] == '\\') {
                ++p_;
                if (p_ >= n_) throw std::runtime_error("JSON unterminated escape");
                char c = s_[p_++];
                switch (c) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p_ + 4 > n_) throw std::runtime_error("JSON bad \\u");
                        uint32_t cp = parse_hex4(s_ + p_);
                        p_ += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && p_ + 6 <= n_ && s_[p_] == '\\' && s_[p_ + 1] == 'u') {
                            uint32_t lo = parse_hex4(s_ + p_ + 2);
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                p_ += 6;
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            } else {
                                cp = 0xFFFD;
                            }
                        } else if (cp >= 0xD800 && cp <= 0xDFFF) {
                            cp = 0xFFFD;
                        }
                        json_append_utf8(out, cp);
                        break;
                    }
                    default: throw std::runtime_error("JSON invalid escape");
                }
            } else {
                if (static_cast<unsigned char>(s_[p_]) < 32) throw std::runtime_error("JSON control character");
                out.push_back(s_[p_++]);
            }
        }
        if (p_ >= n_ || s_[p_] != '"') throw std::runtime_error("JSON unterminated string");
        ++p_;
        return out;
    }

    JsonVal parse_val(int depth) {
        if (depth > kMaxDepth) throw std::runtime_error("JSON maximum nesting depth exceeded");
        char c = peek();
        if (c == '"') return JsonVal(parse_str());
        if (c == '{') {
            ++p_;
            JsonVal v(JsonVal::Map{});
            if (peek() == '}') { ++p_; return v; }
            while (true) {
                std::string k = parse_str();
                if (peek() != ':') throw std::runtime_error("JSON expected :");
                ++p_;
                const bool new_field = v.obj().emplace(std::move(k), parse_val(depth + 1)).second;
                if (unique_fields_ && !new_field) throw std::runtime_error("JSON duplicate object key");
                char sep = peek();
                if (sep == ',') { ++p_; continue; }
                if (sep == '}') { ++p_; break; }
                throw std::runtime_error("JSON expected , or }");
            }
            return v;
        }
        if (c == '[') {
            ++p_;
            JsonVal v(JsonVal::List{});
            if (peek() == ']') { ++p_; return v; }
            while (true) {
                v.arr().push_back(parse_val(depth + 1));
                char sep = peek();
                if (sep == ',') { ++p_; continue; }
                if (sep == ']') { ++p_; break; }
                throw std::runtime_error("JSON expected , or ]");
            }
            return v;
        }
        if (c == 't' && p_ + 4 <= n_ && std::memcmp(s_ + p_, "true", 4) == 0) { p_ += 4; return JsonVal(true); }
        if (c == 'f' && p_ + 5 <= n_ && std::memcmp(s_ + p_, "false", 5) == 0) { p_ += 5; return JsonVal(false); }
        if (c == 'n' && p_ + 4 <= n_ && std::memcmp(s_ + p_, "null", 4) == 0) { p_ += 4; return JsonVal{}; }
        const size_t start = p_;
        const auto current = [&] { return p_ < n_ ? s_[p_] : '\0'; };
        const auto digits = [&] {
            const size_t start_digits = p_;
            while (current() >= '0' && current() <= '9') ++p_;
            if (p_ == start_digits) throw std::runtime_error("JSON expected number digit");
        };
        if (current() == '-') ++p_;
        if (current() == '0') ++p_;
        else digits();
        if (current() == '.') {
            ++p_;
            digits();
        }
        if (current() == 'e' || current() == 'E') {
            ++p_;
            if (current() == '+' || current() == '-') ++p_;
            digits();
        }
        const auto* begin = s_ + start;
        const auto* end = s_ + p_;
        if (std::string_view(begin, end - begin).find_first_of(".eE") != std::string_view::npos) {
            double d;
            auto [ptr, ec] = std::from_chars(begin, end, d);
            if (ptr != end || ec != std::errc{} || !std::isfinite(d))
                throw std::runtime_error("JSON invalid floating point number");
            return JsonVal(d);
        }
        int64_t n;
        auto [ptr, ec] = std::from_chars(begin, end, n);
        if (ptr == end && ec == std::errc{}) return JsonVal(n);
        if (allow_unsigned_) {
            uint64_t u;
            auto [last, err] = std::from_chars(begin, end, u);
            if (last == end && err == std::errc{}) return JsonVal(u);
        }
        throw std::runtime_error("JSON integer out of range");
    }

public:
    static JsonVal parse(const char* data, size_t len) {
        JsonParser jp(data, len);
        return jp.parse_val(0);
    }
    static JsonVal parse(const std::string& s) { return parse(s.data(), s.size()); }
    // Whole-document parse: throws on a syntax error and on anything after the first value.
    // parse() stops at the end of the first value and ignores the rest, which is right for embedded
    // fragments but accepts `{"a":1} garbage` as a request body.
    static JsonVal parse_document(const std::string& s, bool unique_fields = false, bool allow_unsigned = false) {
        JsonParser jp(s.data(), s.size());
        jp.unique_fields_ = unique_fields;
        jp.allow_unsigned_ = allow_unsigned;
        JsonVal v = jp.parse_val(0);
        jp.skip_ws();
        if (jp.p_ != jp.n_) throw std::runtime_error("JSON unexpected data after the first value");
        return v;
    }
    static bool try_parse_strict(const std::string& s, JsonVal& out, bool unique_fields = false) {
        try {
            out = parse_document(s, unique_fields);
            return true;
        } catch (...) {
            return false;
        }
    }
};

inline std::string json_stringify(const JsonVal& v) {
    switch (v.type()) {
        case JsonVal::Null:
            return "null";
        case JsonVal::Bool:
            return v.as_bool() ? "true" : "false";
        case JsonVal::Number: {
            if (v.is_uint()) return std::to_string(v.as_uint());
            if (v.is_int()) return std::to_string(v.as_int());
            if (!std::isfinite(v.as_double())) return "null";
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", v.as_double());
            return std::string(buf);
        }
        case JsonVal::String:
            return json_escape(v.as_str());
        case JsonVal::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr().size(); ++i) {
                if (i) out.push_back(',');
                out += json_stringify(v.arr()[i]);
            }
            out.push_back(']');
            return out;
        }
        case JsonVal::Object: {
            std::string out = "{";
            bool first = true;
            for (const auto& kv : v.obj()) {
                if (!first) out.push_back(',');
                first = false;
                out += json_escape(kv.first);
                out.push_back(':');
                out += json_stringify(kv.second);
            }
            out.push_back('}');
            return out;
        }
    }
    return "null";
}

inline std::string json_stringify_py(const JsonVal& v) {
    switch (v.type()) {
        case JsonVal::Null:
            return "null";
        case JsonVal::Bool:
            return v.as_bool() ? "true" : "false";
        case JsonVal::Number: {
            if (v.is_uint()) return std::to_string(v.as_uint());
            if (v.is_int()) return std::to_string(v.as_int());
            if (!std::isfinite(v.as_double())) return "null";
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", v.as_double());
            return std::string(buf);
        }
        case JsonVal::String:
            return json_escape(v.as_str());
        case JsonVal::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr().size(); ++i) {
                if (i) out += ", ";
                out += json_stringify_py(v.arr()[i]);
            }
            out.push_back(']');
            return out;
        }
        case JsonVal::Object: {
            // Match standard OpenAI / Python dict insertion order for tool & JSON Schema objects
            // so BPE tokens and Qwen4 PLE N-gram hashes match encoding_qwen4.py's json.dumps().
            static const char* kPreferredOrder[] = {
                "type", "function", "name", "description", "parameters",
                "properties", "items", "enum", "required", "additionalProperties"
            };
            std::string out = "{";
            bool first = true;
            auto emit_kv = [&](const std::string& k, const JsonVal& val) {
                if (!first) out += ", ";
                first = false;
                out += json_escape(k);
                out += ": ";
                out += json_stringify_py(val);
            };
            for (const char* pk : kPreferredOrder) {
                auto it = v.obj().find(pk);
                if (it != v.obj().end()) emit_kv(it->first, it->second);
            }
            for (const auto& kv : v.obj()) {
                bool listed = false;
                for (const char* pk : kPreferredOrder) {
                    if (kv.first == pk) { listed = true; break; }
                }
                if (!listed) emit_kv(kv.first, kv.second);
            }
            out.push_back('}');
            return out;
        }
    }
    return "null";
}
