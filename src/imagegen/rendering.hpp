// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once
#include "decoder.hpp"
#include "edit.hpp"
#include "prompt.hpp"
#include "request.hpp"
#include <iomanip>
#include <cstdio>
#include <memory>
#include <map>
#include <sstream>

namespace xe2::imagegen {
using Tokens = std::vector<int64_t>;
using Latent = std::vector<float>;

// Only extra denoiser approximations count. Checkpoint quantization and
// exact conditioning caches are shared by both profiles.
struct ExecutionProfile {
    const char* profile;
    size_t int8_steps;
    size_t predicted_blocks;
    size_t skipped_blocks;
    std::string fields(std::initializer_list<std::pair<bool, const char*>> methods) const;
};

std::string hash_bytes(const void*, size_t);
// Shared by preflight, VAE and snapback. A batch can refer to the same
// file in multiple jobs or roles. Keep large batches bounded by spilling
// decoded planes to a single anonymous file.
class InputImages {
    struct Entry {
        InputImage input;
        long offset = -1;
        bool alpha = false;
    };
    std::map<std::filesystem::path,Entry> files;
    size_t resident = 0;
    std::unique_ptr<FILE,int(*)(FILE*)> spill{nullptr,std::fclose};
    Image restored;
public:
    explicit InputImages(const std::vector<Request>& jobs, bool preview);
    const Image& geometry(const std::filesystem::path& path) const { return files.at(path).input.image; }
    // A spilled view is valid until the next get().
    const Image& get(const std::filesystem::path& path);
    std::string digests(const std::vector<Request>& jobs) const;
};
PromptTokenizer prompt_tokenizer(const std::filesystem::path&);
std::vector<std::string> checkpoint_identity(const std::filesystem::path& manifest,
    const std::string& contents, const JsonVal& doc, std::initializer_list<const char*> tokenizer_files);
std::string describe(const Request&, const Tokens&, const Tokens&, const Latent&);
void write(const std::filesystem::path&, const std::string&);
std::string rgb_hash(const Image&);
void postprocess_image(const Request&, InputImages&, Image& image,
                       const std::filesystem::path& output, const std::string& stem);

template<typename T>
std::string array(const std::vector<T>& values) {
    std::ostringstream stream;
    stream << '[' << std::setprecision(10);
    for (size_t i = 0; i < values.size(); ++i) stream << (i?",":"") << values[i];
    return stream.str()+"]";
}

// The current two models share a patchified 32-channel VAE. Other codecs
// can use Generation directly without depending on this layout.
struct LatentFormat {
    std::array<float,128> scale{}, shift{};
    LatentFormat() { scale.fill(1); }
};

struct EncodedImages {
    ReferenceTokens refs;
    Latent init, mask;
    void prepare(const Request&, InputImages&, Decoder&, SafetensorsStore&, const LatentFormat&,
                 LastVaeInput&, ReferenceLayout);
};
} // namespace xe2::imagegen
