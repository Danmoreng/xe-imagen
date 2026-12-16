// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "l0_runtime.hpp"
#include <utility>

namespace xe2::imagegen {
// The inference thread owns all buffers. Their runtime must outlive them.
// Keep typed views separate: kernel argument binding needs actual pointers.
class DeviceBuffer {
    L0Runtime* rt_ = nullptr;
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
public:
    DeviceBuffer() = default;
    DeviceBuffer(L0Runtime& rt, size_t bytes)
        : rt_(&rt), ptr_(bytes ? rt.alloc_device(bytes) : nullptr), bytes_(bytes) {}
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept { swap(other); }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        DeviceBuffer incoming(std::move(other));
        swap(incoming);
        return *this;
    }
    ~DeviceBuffer() noexcept {
        try { reset(); }
        catch (...) { /* The runtime owns deferred cleanup. */ }
    }
    void swap(DeviceBuffer& other) noexcept {
        std::swap(rt_, other.rt_);
        std::swap(ptr_, other.ptr_);
        std::swap(bytes_, other.bytes_);
    }
    template<class T = void> T* get() const noexcept { return static_cast<T*>(ptr_); }
    size_t size() const noexcept { return bytes_; }
    void* release() noexcept {
        bytes_ = 0;
        rt_ = nullptr;
        return std::exchange(ptr_, nullptr);
    }
    void reset() {
        if (!ptr_) return;
        // Transfer sole responsibility back to the runtime before any
        // throwing call. A failed reset must not retry in this destructor.
        auto* runtime = rt_;
        auto* allocation = release();
        try { runtime->free_device(allocation); }
        catch (...) {
            // Teardown will reclaim tracked memory only after a confirmed drain.
            runtime->try_drain_for_teardown();
            throw;
        }
    }
};
} // namespace xe2::imagegen
