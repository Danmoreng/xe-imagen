// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for the standalone XE Imagen runtime.
#pragma once
#include "plan.hpp"
#include "vae_tiles.hpp"
#include "qwen_geometry.hpp"
#include "proto_common.hpp"

namespace xe2::imagegen::planning {
using proto::jv_bool;
using proto::jv_int;
using proto::jv_obj;
using proto::jv_str;
using Bytes = uint64_t;
constexpr Bytes MiB = 1ULL << 20;
constexpr Bytes max_bytes = 1ULL << 40; // bound each component and profile field before summing
constexpr Bytes align(Bytes n) { return (n + 4095) & ~Bytes{4095}; }

inline void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error("Image plan: " + reason);
}

inline void fields(const JsonVal& obj, std::initializer_list<const char*> names) {
    require(obj.type() == JsonVal::Object, "expected object");
    for (auto key : names) require(obj.has(key), std::string("missing field ") + key);
    require(obj.obj().size() == names.size(), "unknown field");
}

inline Bytes number(const JsonVal& v, const std::string& key, Bytes lo = 1, Bytes hi = max_bytes) {
    require(v.type() == JsonVal::Number && v.is_int() && v.as_int() >= 0 &&
            Bytes(v.as_int()) >= lo && Bytes(v.as_int()) <= hi, "invalid integer for " + key);
    return Bytes(v.as_int());
}

struct Job {
    Flux2VaeGeometry shape;
    VaeTiles tiles;
    Bytes text, device, reserve, max_alloc;
};

inline Job parse_job(const JsonVal& request, const JsonVal& profile) {
    fields(request, {"width", "height", "text_rows"});
    fields(profile, {"device_bytes", "reserve_bytes", "max_alloc_bytes"});
    const auto width = number(request.at("width"), "width", 256, 8192);
    const auto height = number(request.at("height"), "height", 256, 8192);
    const auto device = number(profile.at("device_bytes"), "device_bytes");
    const auto text_rows = number(request.at("text_rows"), "text_rows");
    check_text_rows(text_rows);
    return {Flux2VaeGeometry(int(width), int(height)), VaeTiles(int(width),int(height)), text_rows, device,
            number(profile.at("reserve_bytes"), "reserve_bytes", 0, device),
            number(profile.at("max_alloc_bytes"), "max_alloc_bytes", 1, device)};
}

inline Bytes tensor_size(const std::string& name, const TensorSpec& t) {
    if (name == "bn.num_batches_tracked" && t.dtype == "I64" && t.shape.empty()) return 8;
    require(!name.empty() && (t.dtype == "BF16" || t.dtype == "F32" || t.dtype == "U8" || t.dtype == "I8"),
            "unsupported tensor/dtype " + name);
    Bytes bytes = t.dtype == "F32" ? 4 : t.dtype == "BF16" ? 2 : 1;
    for (auto dim : t.shape) {
        require(dim && dim <= max_bytes / bytes, "invalid or overflowing shape " + name);
        bytes *= dim;
    }
    return bytes;
}


inline void pin(const JsonVal& files, const char* role, Bytes bytes, const char* sha) {
    const auto& shards = files.at(role).arr();
    require(shards.size() == 1 && number(shards.front().at("bytes"), "bytes") == bytes
            && shards.front().at("sha256").as_str() == sha, std::string("wrong official model component ") + role);
}
inline void pin_flux2_vae(const JsonVal& files) {
    pin(files, "vae", 336211292, "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3");
}
} // namespace xe2::imagegen::planning
