// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for the standalone XE Imagen runtime.

#include "planning.hpp"
#include "verified.hpp"
#include "convrot.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <bit>
#include <fstream>
#include <future>
#include <set>
#ifdef XE_IMAGEGEN_OPENSSL
#include <openssl/evp.h>
#include <memory>
#endif
#include <stdexcept>

namespace xe2::imagegen {
using namespace planning;
namespace {

namespace fs = std::filesystem;
// A ConvRot flag is required independently of the signed codes and shape.
void read_config(std::ifstream& input, const std::string& name, Bytes offset, TensorSpec& t) {
    require(t.shape.size() == 1 && t.shape[0] <= 4096, "invalid config size " + name);
    std::string encoded(t.shape[0], '\0');
    require(bool(input.seekg(offset).read(encoded.data(), encoded.size())), "short config " + name);
    if (name.ends_with(".comfy_attention.config")) {
        // Some blocks deliberately disable quantized attention with a padded [].
        const auto conf = JsonParser::parse_document(encoded, true);
        require(
            (conf.type() == JsonVal::Object && conf.obj().size() == 1 &&
             conf.at("attention").as_str() == "comfy_kitchen_int8") ||
                (conf.type() == JsonVal::Array &&
                 (conf.arr().empty() || (conf.arr().size() == 1 && conf.arr().front().type() == JsonVal::Object &&
                                       conf.arr().front().obj().size() == 1 &&
                                       conf.arr().front().at("attention").as_str() == "comfy_kitchen_int8"))),
            "unsupported attention metadata");
    } else {
        require(name.ends_with(".comfy_quant"), "unknown U8 tensor " + name);
        t.rotation_group = ConvRot::parse(encoded).group_size();
    }
}

// Parse only bounded headers. Strict document parsing also rejects duplicate
// keys within a shard, which would otherwise mask one of the tensor ranges.
void inspect_header(std::ifstream& input, const std::string& header, Bytes payload, Inventory& dst) {
    require(!header.empty() && header.front() == '{', "invalid safetensors header");
    const auto doc = JsonParser::parse_document(header, true);
    std::vector<std::pair<Bytes, Bytes>> spans;
    for (const auto& [name, entry] : doc.obj()) {
        if (name == "__metadata__") {
            require(entry.type() == JsonVal::Object, "invalid metadata");
            for (const auto& kv : entry.obj()) require(kv.second.type() == JsonVal::String, "invalid metadata value");
            continue;
        }
        fields(entry, {"shape", "dtype", "data_offsets"});
        const auto& shape = entry.at("shape");
        const auto& offsets = entry.at("data_offsets");
        require(shape.type() == JsonVal::Array && offsets.type() == JsonVal::Array &&
                offsets.arr().size() == 2, "invalid dimensions or offsets " + name);
        TensorSpec t{entry.at("dtype").as_str(), {}};
        for (const auto& dim : shape.arr()) t.shape.push_back(number(dim, name));
        const auto start = number(offsets.arr()[0], name, 0, payload);
        const auto end = number(offsets.arr()[1], name, start, payload);
        require(end - start == tensor_size(name, t), "byte size mismatch " + name);
        if (t.dtype == "U8") read_config(input, name, 8 + header.size() + start, t);
        require(dst.emplace(name, std::move(t)).second, "duplicate tensor " + name);
        spans.emplace_back(start, end);
    }
    std::sort(spans.begin(), spans.end());
    Bytes offset = 0;
    for (const auto& [start, end] : spans) {
        require(start == offset, "overlap or gap in safetensors payload");
        offset = end;
    }
    require(!spans.empty() && offset == payload, "empty shard or unindexed bytes");
}

void inspect_shard(const fs::path& path, const JsonVal& file, Inventory& dst) {
    static_assert(std::endian::native == std::endian::little);
    const auto size = number(file.at("bytes"), "bytes", 9);
    const auto& digest = file.at("sha256").as_str();
    require(digest.size() == 64 && digest.find_first_not_of("0123456789abcdef") == std::string::npos,
            "expected lowercase SHA-256");
    require(fs::is_regular_file(path) && fs::file_size(path) == size, "shard size mismatch");
    const auto version = file_version(path);
    const Verification stamp(path,digest,version);
    const bool cached = stamp.hit();
    std::ifstream input(path, std::ios::binary);
#ifdef XE_IMAGEGEN_OPENSSL
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> hash(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    require(hash && EVP_DigestInit_ex(hash.get(), EVP_sha256(), nullptr) == 1, "SHA-256 init");
#else
    Sha256 hash;
#endif
    auto read = [&](char* out, Bytes n) {
        require(bool(input.read(out, n)), "short shard read");
        if (cached) return;
#ifdef XE_IMAGEGEN_OPENSSL
        require(EVP_DigestUpdate(hash.get(), out, n) == 1, "SHA-256 update");
#else
        hash.update({reinterpret_cast<const uint8_t*>(out), size_t(n)});
#endif
    };
    Bytes hlen{};
    read(reinterpret_cast<char*>(&hlen), 8);
    require(hlen <= size - 8 && hlen <= 8 * MiB, "bad header length");
    std::string header(hlen, '\0');
    read(header.data(), hlen);
    const auto payload = size - 8 - hlen;
    inspect_header(input, header, payload, dst);
    if (cached) {
        require(version==file_version(path),"checkpoint changed during header inspection");
        return;
    }
    input.seekg(8 + hlen);
    std::vector<char> buf(MiB);
    for (Bytes i = 0; i < payload; i += MiB) read(buf.data(), std::min(MiB, payload - i));
#ifdef XE_IMAGEGEN_OPENSSL
    Sha256Digest actual{};
    require(EVP_DigestFinal_ex(hash.get(), actual.data(), nullptr) == 1, "SHA-256 final");
#else
    auto actual = hash.finish();
#endif
    require(input.peek() == std::char_traits<char>::eof() && sha256_hex(actual) == digest,
            "SHA-256 mismatch " + path.filename().string());
    require(version==file_version(path),"checkpoint changed during verification");
    stamp.publish();
}

} // namespace

void verify_grounding_weights(const fs::path& encoder) {
    auto file = jv_obj();
    file.obj() = {{"bytes",jv_int(9350798360)},{"sha256",jv_str("8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f")}};
    Inventory inv;
    inspect_shard(encoder,file,inv);
}

std::string verify_magic_weights(const fs::path& encoder, const fs::path& adapter, const fs::path& dflash) {
    auto verify = [](const fs::path& path, int64_t size, const char* sha) {
        auto file = jv_obj();
        file.obj() = {{"bytes",jv_int(size)},{"sha256",jv_str(sha)}};
        Inventory inv;
        inspect_shard(path,file,inv);
    };
    const bool community = !dflash.empty() && fs::file_size(dflash)==1258362080;
    if (community)
        verify(dflash,1258362080,"574e565acb99fd65c090ed488c716cfafb578b46184d2d1b4e63b139ce7b0b85");
    else if (!dflash.empty())
        verify(dflash,1258362136,"b8cf0cc1f5394ddf55dbb097b8e3149bdf2a511930e51ec1eec483411110c661");
    verify_grounding_weights(encoder);
    verify(adapter,840052936,"6619532aa6cd3ee869a5efeb7f808b35fbdf48c0e96e52bcba24fdcedf2670c0");
    return dflash.empty() ? "none" : community ? "veladraft-200k" : "veladraft-v0.3.1";
}

static auto discovery_time(const fs::path& path) {
    std::error_code ec;
    return fs::last_write_time(path,ec);
}

bool discovery_changed(const DiscoveryTimes& watch) {
    return watch.empty() || std::any_of(watch.begin(),watch.end(),[](const auto& entry) {
        return discovery_time(entry.first) != entry.second;
    });
}

bool installed(const ModelProfile& model, const fs::path& manifest, DiscoveryTimes* watch) {
    if (model.family == default_model.family) return true;
    auto track = [&](const fs::path& path) {
        if (watch && !watch->contains(path)) watch->emplace(path,discovery_time(path));
    };
    try {
        track(manifest.parent_path().empty() ? "." : manifest.parent_path());
        track(manifest);
        const auto root = fs::canonical(manifest).parent_path();
        track(root);
        track(root / model.manifest);
        const auto path = fs::canonical(root / model.manifest);
        if (path.parent_path() != root || !fs::is_regular_file(path)) return false;
        const auto size = fs::file_size(path);
        if (!size || size > MiB) return false;
        std::ifstream input(path, std::ios::binary);
        std::string text(size, 0);
        if (!input.read(text.data(), text.size()) || input.peek() != std::char_traits<char>::eof()) return false;
        const auto doc = JsonParser::parse_document(text, true);
        if (doc.at("model_type").as_str() != model.type) return false;
        if (model.extra_tokenizer) track(root / "tokenizer");
        if (model.extra_tokenizer && !fs::is_regular_file(root / "tokenizer" / model.extra_tokenizer))
            return false;
        for (auto role : {"dit", "encoder", "vae"}) {
            const auto& files = doc.at("components").at(role).arr();
            if (files.empty()) return false;
            for (const auto& file : files) {
                const auto& name = file.at("path").as_str();
                if (name.empty() || !fs::path(name).is_relative() || name.find(char(0)) != name.npos) return false;
                const auto candidate = (root / name).lexically_normal();
                const auto rel = candidate.lexically_relative(root);
                if (rel.empty() || *rel.begin() == "..") return false;
                track(candidate.parent_path());
                const auto component = fs::canonical(candidate);
                track(component.parent_path());
                const auto relative = component.lexically_relative(root);
                if (relative.empty() || *relative.begin() == ".." || !fs::is_regular_file(component)) return false;
            }
        }
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

JsonVal plan(const fs::path& manifest, JsonVal* verified_manifest) {
    require(fs::is_regular_file(manifest), "manifest must be a regular file");
    auto size = fs::file_size(manifest);
    require(size && size <= MiB, "bad manifest size");
    std::ifstream input(manifest, std::ios::binary);
    std::string text(size, '\0');
    require(bool(input.read(text.data(), size)) && input.peek() == std::char_traits<char>::eof(), "manifest read");
    auto doc = JsonParser::parse_document(text, true);
    fields(doc, {"version", "model_type", "layout", "precision", "components", "request", "profile"});
    number(doc.at("version"), "version", 1, 1);
    const auto& precision = doc.at("precision").as_str();
    const auto& model = manifest_profile(doc.at("model_type").as_str());
    require(doc.at("layout").as_str() == "comfy", "unsupported image layout");
    const auto& files = doc.at("components");
    fields(files, {"encoder", "dit", "vae"});
    // Reject invalid geometry and pin the checkpoint before reading large shards.
    static constexpr auto validate = ImageModels::handlers([](auto backend) { return &decltype(backend)::validate_manifest; });
    validate.at(static_cast<size_t>(model.family))(doc);
    const auto root = fs::canonical(manifest).parent_path();
    std::set<fs::path> paths;
    // Resolve every path, including cross-component duplicates, before
    // starting I/O. Validate headers and file identities even on cache hits.
    using Shards = std::vector<std::pair<fs::path, const JsonVal*>>;
    auto resolve = [&](const std::string& role) {
        Shards shards;
        const auto& list = files.at(role);
        require(list.type() == JsonVal::Array && !list.arr().empty(), "missing shards " + role);
        for (const auto& file : list.arr()) {
            fields(file, {"path", "bytes", "sha256"});
            const auto& name = file.at("path").as_str();
            require(!name.empty() && name.find('\0') == std::string::npos && fs::path(name).is_relative(),
                    "expected relative shard path");
            const auto path = fs::canonical(root / name);
            const auto relative = path.lexically_relative(root);
            require(!relative.empty() && *relative.begin() != ".." && paths.insert(path).second,
                    "duplicate shard or outside manifest root");
            shards.emplace_back(path,&file);
        }
        return shards;
    };
    auto inspect = [](const Shards& shards) {
        Inventory tensors;
        for (const auto& [path,file] : shards) inspect_shard(path,*file,tensors);
        return tensors;
    };
    const auto encoder = resolve("encoder"), dit = resolve("dit"), vae = resolve("vae");
    auto text_check = std::async(std::launch::async,inspect,std::cref(encoder));
    auto image_tensors = inspect(dit);
    static constexpr auto account = ImageModels::handlers([](auto backend) { return &decltype(backend)::memory_plan; });
    const Components weights{text_check.get(), std::move(image_tensors), inspect(vae), precision};
    auto report = account.at(static_cast<size_t>(model.family))(doc, weights);
    const auto digest = sha256_bytes({reinterpret_cast<const uint8_t*>(text.data()), text.size()});
    report.obj()["manifest_sha256"] = jv_str(sha256_hex(digest));
    if (verified_manifest) *verified_manifest = std::move(doc);
    return report;
}

} // namespace xe2::imagegen
