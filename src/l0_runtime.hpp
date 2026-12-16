// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "env_flag.hpp"
#include "kernel_spill_gate.hpp"
#include "host_profile.hpp"
#include <level_zero/ze_api.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>
#include <cassert>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace xe2 {

inline void ze_check(ze_result_t r, const char* what) {
    if (r != ZE_RESULT_SUCCESS) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "Level Zero error 0x%x in %s", (unsigned)r, what);
        throw std::runtime_error(buf);
    }
}

class L0Runtime {
public:
    using ZexImportExtPtrFn  = ze_result_t (*)(ze_driver_handle_t, void*, size_t);
    using ZexReleaseExtPtrFn = ze_result_t (*)(ze_driver_handle_t, void*);

    ze_driver_handle_t driver_ = nullptr;
    ze_device_handle_t device_ = nullptr;
    ze_context_handle_t context_ = nullptr;
    bool owns_context_ = true;
    uint32_t compute_ord_ = 0;
    ze_command_queue_handle_t queue_ = nullptr;
    ze_command_list_handle_t cmdlist_ = nullptr;
    ze_command_list_handle_t active_cl_ = nullptr;
    std::vector<ze_command_list_handle_t> recorded_cls_;
    std::string device_name_;
    uint32_t device_id_ = 0;
    uint32_t ip_version_ = 0;
    std::string arch_tag_; // "bmg_g21" (B50/B60/B580), "bmg_g31" (B65/B70), or "" (SPIR-V JIT)
    bool force_spirv_ = false;
    bool dma_fault_poisoned_ = false;
    bool try_drain_for_teardown() noexcept;

    // Host memory passed to h2d() or d2h() must outlive the copies. A scope that owns such memory holds
    // one of these: an exception leaving the scope drains the immediate list first. A list that cannot be
    // drained is marked poisoned, so teardown never frees memory the device may still touch.
    class DmaUnwindGuard {
    public:
        explicit DmaUnwindGuard(L0Runtime& rt) noexcept : rt_(rt), uncaught_(std::uncaught_exceptions()) {}
        DmaUnwindGuard(const DmaUnwindGuard&) = delete;
        DmaUnwindGuard& operator=(const DmaUnwindGuard&) = delete;
        ~DmaUnwindGuard() {
            if (std::uncaught_exceptions() <= uncaught_) return;
            try {
                rt_.sync_pending();
            } catch (...) {
                rt_.dma_fault_poisoned_ = true;
            }
        }

    private:
        L0Runtime& rt_;
        const int uncaught_;
    };
    mutable bool spirv_notified_ = false;
    uint64_t total_vram_bytes_ = 0;
    bool vram_capped_ = false;
    uint64_t max_alloc_bytes_ = 0;
    std::atomic<uint64_t> alloc_device_bytes_{0};
#ifdef XE_IMAGEGEN_METRICS
    // Single-stream offline runner only. Count submitted copies independently
    // of model code, including copies from the bounded file uploader.
    uint64_t image_h2d_bytes_ = 0, image_d2h_bytes_ = 0, image_peak_bytes_ = 0;
#endif

    bool uncompressed_ = false;
    bool has_compression_hints_ext_ = false;

    std::vector<ze_module_handle_t> modules_;
    std::unordered_map<std::string, ze_kernel_handle_t> kernels_;
    std::unordered_map<ze_kernel_handle_t, std::string> kernel_names_;
    struct KernelMemoryProps {
        uint32_t spill_mem_size = 0;
        uint32_t private_mem_size = 0;
        uint32_t max_subgroup_size = 0;
    };
    std::unordered_map<ze_kernel_handle_t, KernelMemoryProps> kernel_mem_props_;
    size_t spilling_kernel_count_ = 0;
    bool allow_kernel_spills_ = false;
    // Allocation and command submission belong to the inference thread.
    const std::thread::id owner_ = std::this_thread::get_id();
    std::unordered_map<void*, size_t> device_allocs_;
    std::vector<void*> host_allocs_;
    ZexImportExtPtrFn  zex_import_ext_ptr_  = nullptr;
    ZexReleaseExtPtrFn zex_release_ext_ptr_ = nullptr;
    bool               zex_import_probed_   = false;
    std::vector<std::pair<void*, size_t>> imported_host_allocs_;

    // Zero-skew GPU kernel timestamp profiler (enabled via XE_SERVE_TS_PROFILE=1)
    bool ts_enabled_ = false;
    bool ts_recording_ = false;
    double ts_ns_per_tick_ = 0.0;
    uint64_t ts_mask_ = UINT64_MAX;
    ze_event_pool_handle_t ts_pool_ = nullptr;
    std::vector<ze_event_handle_t> ts_events_;
    std::vector<std::string> ts_launch_names_;
    size_t ts_cursor_ = 0;

    void ts_init(size_t max_events = 4096);
    void ts_begin();
    void ts_dump(const char* tag, double wall_ms);

    struct GpuDeviceInfo {
        std::string name;
        uint64_t vram_bytes = 0;
        uint32_t device_id = 0;
        std::string arch_tag;
    };

    static void list_devices();
    static std::vector<GpuDeviceInfo> probe_devices();
    explicit L0Runtime(int device_idx = 0, ze_context_handle_t shared_ctx = nullptr);
    ~L0Runtime();

    L0Runtime(const L0Runtime&) = delete;
    L0Runtime& operator=(const L0Runtime&) = delete;

    ze_module_handle_t load_zebin(const std::string& path);
    ze_module_handle_t load_spirv(const std::string& path, const std::string& build_flags);
    ze_module_handle_t load_module(const std::string& kernel_dir, const std::string& stem,
                                   const std::string& jit_build_flags = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    void check_vram_budget(size_t extra_bytes, const char* what) const;
    ze_kernel_handle_t get_kernel(ze_module_handle_t mod, const std::string& name);
    ze_kernel_handle_t try_get_kernel(ze_module_handle_t mod, const std::string& name);

    void* alloc_device(size_t bytes, size_t align = 64);
    void* alloc_host(size_t bytes, size_t align = 64);
    void* alloc_host_cached(size_t bytes, size_t align = 64);
    void* alloc_host_wc(size_t bytes, size_t align = 64);
    void free_host(void* ptr);
    void free_device(void* ptr, size_t legacy_bytes = 0);
    void* alloc_imported_host(size_t bytes);
    void  free_imported_host(void* ptr, size_t bytes = 0);

    void h2d(void* dst_dev, const void* src_host, size_t bytes);
    void d2h(void* dst_host, const void* src_dev, size_t bytes);
    void d2d(void* dst_dev, const void* src_dev, size_t bytes);
    void memset_zero(void* dst_dev, size_t bytes);
    void barrier();
    void sync();
    void sync_pending();
    ze_command_list_handle_t begin_record();
    void end_record(ze_command_list_handle_t cl);
    void execute_recorded(ze_command_list_handle_t cl);
    void submit_recorded(ze_command_list_handle_t cl);
    void sync_queue();
    void destroy_recorded(ze_command_list_handle_t cl);

    // The immediate list and the replay queue are independent. Wait only
    // when a replay has been submitted since the last queue synchronization.
    uint64_t submit_seq_ = 0;
    uint64_t synced_seq_ = 0;
    uint64_t records_ = 0; // begin_record*() calls: a step that recorded a graph is not a clean timing sample
    // XE_L0_SPIN_SYNC=1: sync()/sync_queue() poll with a zero timeout (spin, then yield) before they block.
    bool spin_sync_ = false;
    std::optional<HostScope> record_phase_; // XE_SERVE_HOST_PROFILE "record", open from begin_record* to the end
    // Drops a recording that failed: later appends go to the immediate list again.
    void abort_record() noexcept { active_cl_ = cmdlist_; record_phase_.reset(); }

    template <typename T>
    static void set_one_arg(ze_kernel_handle_t k, uint32_t idx, const T& v) {
        if constexpr (std::is_pointer_v<T>) {
            const void* p = static_cast<const void*>(v);
            ze_check(zeKernelSetArgumentValue(k, idx, sizeof(void*), &p), "zeKernelSetArgumentValue(ptr)");
        } else {
            ze_check(zeKernelSetArgumentValue(k, idx, sizeof(T), &v), "zeKernelSetArgumentValue(scalar)");
        }
    }

    template <typename... Args>
    void launch(ze_kernel_handle_t k,
                uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t lx, uint32_t ly, uint32_t lz,
                const Args&... args) {
        drain_before_imm_append();
        ze_check(zeKernelSetGroupSize(k, lx, ly, lz), "zeKernelSetGroupSize");
        uint32_t idx = 0;
        (set_one_arg(k, idx++, args), ...);
        ze_group_count_t gc{gx, gy, gz};
        validate_kernel_dispatch(k);
        ze_event_handle_t sig_ev = nullptr;
        if (ts_recording_ && ts_cursor_ < ts_events_.size()) {
            sig_ev = ts_events_[ts_cursor_];
            auto it = kernel_names_.find(k);
            ts_launch_names_.push_back(it != kernel_names_.end() ? it->second : "unknown");
        }
        const auto status = zeCommandListAppendLaunchKernel(active_cl_, k, &gc, sig_ev, 0, nullptr);
        if (sig_ev) {
            if (status == ZE_RESULT_SUCCESS) ++ts_cursor_;
            else ts_launch_names_.pop_back();
        }
        ze_check(status, "zeCommandListAppendLaunchKernel");
    }

private:
    void cleanup() noexcept;
    ze_kernel_handle_t cache_kernel(ze_kernel_handle_t k, const std::string& key, const std::string& name, bool optional);
    void register_kernel_props(ze_kernel_handle_t k, const std::string& name, bool optional_kernel);
    void validate_kernel_dispatch(ze_kernel_handle_t k) const;
    template <class Wait> ze_result_t host_wait(Wait&& wait); // wait(timeout_ns) -> ze_result_t
    void drain_before_imm_append() {
        if (submit_seq_ > synced_seq_ && active_cl_ == cmdlist_) sync_queue();
    }
};

} // namespace xe2
