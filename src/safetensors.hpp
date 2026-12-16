// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include <cstdint>
#include <string>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace xe2 {

class L0Runtime;

inline size_t dtype_itemsize(const std::string& dt) {
    if (dt == "F32" || dt == "I32" || dt == "U32") return 4;
    if (dt == "BF16" || dt == "F16" || dt == "I16" || dt == "U16") return 2;
    if (dt == "I8" || dt == "U8" || dt == "F8_E4M3" || dt == "F8_E5M2" || dt == "BOOL") return 1;
    if (dt == "F64" || dt == "I64" || dt == "U64") return 8;
    throw std::runtime_error("Unsupported safetensors dtype: " + dt);
}

struct TensorView {
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    std::string dtype;
    std::vector<int64_t> shape;
    uint32_t file_idx = 0;   // shard index: SafetensorsStore::file_path(file_idx)
    uint64_t file_off = 0;   // absolute byte offset of the tensor data inside that shard (8 + header length + data_offsets[0])
};

class SafetensorsStore {
    struct MappedFile {
        std::string path;
        int fd = -1;
        void* base = nullptr;
        size_t size = 0;
        bool evict = false;
    };
    std::vector<MappedFile> files_;
    std::unordered_map<std::string, TensorView> tensors_;

public:
    SafetensorsStore() = default;
    ~SafetensorsStore();
    SafetensorsStore(const SafetensorsStore&) = delete;
    SafetensorsStore& operator=(const SafetensorsStore&) = delete;

    void open_dir(const std::string& model_dir);
    void open_file(const std::string& file_path);
    void close_all();
    void drop_pages() const;

    // Bounded-RAM streaming uploader for large resident tensors. Two aligned 16 MiB host banks alternate
    // pread() (O_DIRECT when the file system accepts it, POSIX_FADV_DONTNEED on buffered fallback) with
    // the previous bank's H2D copy, so checkpoint bytes never pass through the demand-paged mmap or the
    // host page cache as an unbounded resident footprint. The stream owns its banks; upload() returns
    // after the tensor's final DMA has completed.
    class H2DStream {
    public:
        static constexpr size_t kChunkBytes = 16ULL << 20;
        static constexpr size_t kMinStreamBytes = 4ULL << 20;

        explicit H2DStream(L0Runtime& l0);
        ~H2DStream();
        H2DStream(const H2DStream&) = delete;
        H2DStream& operator=(const H2DStream&) = delete;

        void upload(const SafetensorsStore& st, const TensorView& tv, void* dst_dev);
        uint64_t cached_bytes() const { return cached_bytes_; }
        static constexpr size_t max_open_shards = 8;
        size_t open_shards() const { return fds_.size(); }

    private:
        struct Fds {
            int dir = -1, buf = -1;
            bool direct_ok = true;
            uint64_t used = 0;
            Fds() = default;
            ~Fds();
            Fds(const Fds&) = delete;
            Fds& operator=(const Fds&) = delete;
        };
        static constexpr size_t kIoAlign = 4096;
        static constexpr size_t kStageCap = kChunkBytes + kIoAlign;

        L0Runtime& l0_;
        uint8_t* stage_[2] = {nullptr, nullptr};
        bool imported_[2] = {false, false};
        uint64_t sequence_ = 0, cached_bytes_ = 0;
        bool direct_upload_ = false;
        std::unordered_map<std::string, Fds> fds_;

        void ensure_stage();
        Fds& fds_for(const SafetensorsStore& st, uint32_t file_idx);
    };

    // Convenience one-tensor form. Callers that upload several large tensors should keep one H2DStream
    // alive across the load and call stream.upload() so the pinned/aligned banks and shard fds are reused.
    void h2d_from_tensor(L0Runtime& l0, const TensorView& tv, void* dst_dev) const;
    void read_tensor(const TensorView& tv, void* dst_host) const;

    bool has(const std::string& name) const { return tensors_.count(name) > 0; }
    const TensorView& get(const std::string& name) const;
    const auto& tensors() const { return tensors_; }
    size_t num_tensors() const { return tensors_.size(); }
    size_t num_files() const { return files_.size(); }
    const std::string& file_path(uint32_t idx) const { return files_.at(idx).path; }
};

} // namespace xe2
