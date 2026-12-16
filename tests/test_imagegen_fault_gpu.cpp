// SPDX-License-Identifier: Apache-2.0
// Linux-only integration test. The linker wrappers are absent from the CLI.
#include "imagegen/device.hpp"
#include "imagegen/backends/flux3/state.hpp"
#include "imagegen/magic.hpp"
#include "imagegen/progress.hpp"
#include <cassert>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <fstream>
#ifdef NDEBUG
#error "This integration test requires assertions"
#endif
#include <unordered_map>

using namespace xe2;
using namespace xe2::imagegen;
namespace fs = std::filesystem;

namespace {
int countdown = -1;
void* fail_free = nullptr;
bool injected = false;
bool fail_launch = false;
std::unordered_map<void*, size_t> live;
uint64_t bytes() {
    uint64_t result = 0;
    for (const auto& entry : live) result += entry.second;
    return result;
}
void expect_oom(int after, auto run) {
    countdown = after;
    injected = false;
    try { run(); }
    catch (const std::runtime_error& e) {
        if (injected && std::string_view(e.what()).find("zeMemAllocDevice") != std::string_view::npos) return;
        throw;
    }
    throw std::runtime_error("Expected device allocation failure");
}
void expect_cancel(const Observer& observer, auto run) {
    ObserveJob observation(observer);
    try { run(); }
    catch (const Cancelled&) { return; }
    throw std::runtime_error("Cancellation missed");
}
}

extern "C" {
decltype(zeCommandListAppendLaunchKernel) __real_zeCommandListAppendLaunchKernel;
ze_result_t __wrap_zeCommandListAppendLaunchKernel(ze_command_list_handle_t list, ze_kernel_handle_t kernel,
        const ze_group_count_t* groups, ze_event_handle_t signal, uint32_t count, ze_event_handle_t* events) {
    if (std::exchange(fail_launch, false)) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    return __real_zeCommandListAppendLaunchKernel(list, kernel, groups, signal, count, events);
}
decltype(zeMemAllocDevice) __real_zeMemAllocDevice;
decltype(zeMemFree) __real_zeMemFree;
ze_result_t __wrap_zeMemAllocDevice(ze_context_handle_t context, const ze_device_mem_alloc_desc_t* desc,
                                    size_t size, size_t alignment, ze_device_handle_t device, void** ptr) {
    if (countdown >= 0 && countdown-- == 0) {
        injected = true;
        return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    auto status = __real_zeMemAllocDevice(context, desc, size, alignment, device, ptr);
    if (status == ZE_RESULT_SUCCESS) assert(live.emplace(*ptr, size).second);
    return status;
}
ze_result_t __wrap_zeMemFree(ze_context_handle_t context, void* ptr) {
    if (ptr && ptr == fail_free) {
        fail_free = nullptr;
        return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    }
    auto status = __real_zeMemFree(context, ptr);
    if (status == ZE_RESULT_SUCCESS) live.erase(ptr);
    return status;
}
}

static void shard_checks(L0Runtime& rt, const fs::path& root) {
    using Stream = SafetensorsStore::H2DStream;
    constexpr size_t n = Stream::kMinStreamBytes;
    Stream stream(rt);
    DeviceBuffer tmp(rt, n);
    std::vector<char> data(n);
    auto write = [&](const fs::path& path, char value) {
        const std::string header = R"({"x":{"dtype":"I8","shape":[4194304],"data_offsets":[0,4194304]}})";
        const uint64_t length = header.size();
        std::fill(data.begin(), data.end(), value);
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&length), sizeof(length));
        out << header;
        out.write(data.data(), data.size());
        out.close();
        assert(out);
    };
    for (size_t i = 0; i < Stream::max_open_shards + 2; ++i) {
        const auto path = root / ("shard-" + std::to_string(i));
        write(path, char(i+1));
        SafetensorsStore store;
        store.open_file(path.string());
        stream.upload(store, store.get("x"), tmp.get());
        assert(stream.open_shards() == std::min(i + 1, Stream::max_open_shards));
        std::fill(data.begin(), data.end(), 0);
        rt.d2h(data.data(), tmp.get(), n);
        rt.sync();
        assert(std::all_of(data.begin(), data.end(), [i](char c) { return c == char(i+1); }));
        fs::remove(path);
    }
    // A replacement under an evicted key must not mix a checked mapping
    // and new data, including in direct upload mode.
    const auto path = root / "shard-0";
    write(path, 1);
    SafetensorsStore old;
    old.open_file(path.string());
    fs::remove(path);
    write(path, 2);
    try { stream.upload(old, old.get("x"), tmp.get()); assert(false); }
    catch (const std::runtime_error& e) { assert(std::string_view(e.what()).find("replaced") != std::string_view::npos); }
    fs::remove(path);
}

static void runtime_checks(const std::string& kernels, const fs::path& root) {
    IdeogramDevice gpu(1, kernels);
    auto& rt = gpu.l0_;
    shard_checks(rt, root);
    assert(gpu.rows == 1 && gpu.capacity_rows == image_rows);
    const auto baseline = bytes();
    assert(baseline == rt.alloc_device_bytes_.load());
    rt.free_device(rt.alloc_device(257), 9999);
    assert(baseline == rt.alloc_device_bytes_.load());
    try { rt.check_vram_budget(SIZE_MAX, "overflow"); assert(false); }
    catch (const std::runtime_error&) {}
    try { rt.alloc_imported_host(SIZE_MAX); assert(false); }
    catch (const std::overflow_error&) {}
    for (int i = 0; i < 3; ++i) {
        expect_oom(i, [&] { gpu.resize_rows(image_rows + 1); });
        assert(!gpu.a && !gpu.h && !gpu.qkv && !gpu.capacity_rows);
        assert(bytes() == 0 && rt.alloc_device_bytes_ == 0);
        gpu.resize_rows(1);
        assert(bytes() == baseline && rt.alloc_device_bytes_ == baseline);
    }
    DeviceBuffer tmp(rt, 4096);
    auto list = rt.begin_record();
    try { rt.destroy_recorded(list); assert(false); }
    catch (const std::logic_error&) {}
    rt.memset_zero(tmp.get(), tmp.size());
    rt.end_record(list);
    rt.submit_recorded(list);
    tmp.reset();
    assert(rt.submit_seq_ == rt.synced_seq_);
    rt.destroy_recorded(list);
    assert(rt.alloc_device_bytes_ == baseline);
    rt.ts_init(2);
    rt.ts_begin();
    fail_launch = true;
    try { gpu.silu_table(); assert(false); }
    catch (const std::runtime_error&) {}
    assert(!fail_launch && !gpu.silu_values && rt.ts_cursor_ == 0 && rt.ts_launch_names_.empty());
    assert(bytes() == baseline && rt.alloc_device_bytes_ == baseline);
    gpu.silu_table();
    rt.sync_pending();
    assert(rt.ts_cursor_ == 1 && rt.ts_launch_names_.size() == 1);
    rt.ts_dump("retry", 0);
    void* deferred;
    {
        DeviceBuffer buffer(rt, 4096);
        deferred = fail_free = buffer.get();
        try { buffer.reset(); assert(false); }
        catch (const std::runtime_error&) {}
        assert(!buffer.get() && !buffer.size() && !fail_free);
    }
    assert(live.contains(deferred) && !rt.dma_fault_poisoned_);
    // A failed release must not strand the other reference-cache buffers.
    const auto before = bytes();
    void* failed_cache;
    {
        FluxState::ReferenceCache refs(rt);
        refs.prepare(16, 16, 16, 16, UINT64_MAX, 1);
        assert(refs.previous.get() && refs.delta.get() && refs.kv.front().get() && refs.kv.back().get());
        failed_cache = fail_free = refs.previous.get();
        try { refs.release(); assert(false); } catch (const std::runtime_error&) {}
        assert(!refs.previous.get() && !fail_free);
    }
    assert(live.contains(failed_cache) && bytes() == before + live.at(failed_cache));
    // Only runtime teardown may retry the tracked allocations.
}

static void magic_checks(const fs::path& manifest, const std::string& kernels, const fs::path& root) {
    StudioSession session(manifest, kernels, {});
    MagicOptions options;
    options.prompt = "A ceramic vase";
    options.mode = "speed";
    options.flux_caption = true;
    expect_oom(8, [&] { session.enhance(root/"failed-magic", options); });
    assert(session.info().magic == 0 && live.empty());
    expect_cancel([](Progress p) { return p.phase != Phase::prefill; },
                  [&] { session.enhance(root/"retry-magic", options); });
    const auto warm = bytes();
    assert(warm && session.info().magic == warm);
    options.max_length *= 2;
    expect_oom(2, [&] { session.enhance(root/"grow-failed", options); });
    options.max_length /= 2;
    expect_cancel([](Progress p) { return p.phase != Phase::prefill; },
                  [&] { session.enhance(root/"retry-growth", options); });
    assert(bytes() == warm && session.info().magic == warm);
}

static void anima_checks(const fs::path& manifest, const std::string& kernels, const fs::path& root) {
    StudioSession session(manifest, kernels, {});
    auto job = parse_request(JsonParser::parse_document(
        R"({"model":"anima","prompt":"A blue vase","width":512,"height":512,"steps":2,"seed":42,"mode":"quality"})"));
    int index = 0;
    auto render = [&] {
        auto output = root / ("anima-" + std::to_string(++index));
        session.render(output, job, "");
        return JsonParser::parse_document(read_input(output/"report.json")).at("results").arr().at(0).at("rgb_sha256").as_str();
    };
    const auto hash = render();
    const auto quality = bytes();
    job.mode = "speed";
    expect_oom(9, render);
    assert(bytes() == quality && session.info().image == quality);
    assert(render() == hash && bytes() > quality);
    const auto retry = JsonParser::parse_document(read_input(root/"anima-3"/"report.json"));
    assert(retry.at("results").arr().at(0).at("h2d_bytes").as_int() > (1LL << 30));
    int decoded = 0;
    expect_cancel([&](Progress p) { return p.phase != Phase::decoding || ++decoded < 3; }, render);
    assert(render() == hash);
    job.mode = "quality";
    assert(render() == hash && bytes() == quality);
    job.sampling.width = job.sampling.height = 1920;
    expect_oom(1, render);
    job.sampling.width = job.sampling.height = 512;
    assert(render() == hash && bytes() == quality);
    std::cout << "PASS lazy INT8 OOM, decode cancellation and frame resize retry\n";
}

static void image_checks(const fs::path& manifest, const std::string& kernels, const fs::path& root) {
    StudioSession session(manifest, kernels, {});
    auto job = parse_request(JsonParser::parse_document(
        R"({"prompt":"A blue vase","width":512,"height":512,"steps":2,"seed":42,"mode":"speed","cache_threshold":1})"));
    int index = 0;
    auto render = [&] {
        auto output = root / std::to_string(++index);
        session.render(output, job, "");
        return JsonParser::parse_document(read_input(output/"report.json")).at("results").arr().at(0).at("rgb_sha256").as_str();
    };
    // Inject after the conditioning caches have been published, partway
    // through the first DiT layer. Retry on the very same Studio session.
    uint64_t before = 0;
    int loads = 0;
    Observer observer = [&](Progress p) {
        if (p.phase == Phase::loading && ++loads == 2) {
            before = bytes();
            countdown = 5;
        }
        return true;
    };
    {
        ObserveJob observe(observer);
        expect_oom(-1, render);
    }
    assert(before && before == bytes() && before == session.info().image);
    const auto hash = render();
    const auto warm = bytes();
    assert(hash.size() == 64 && warm == session.info().image);
    using Clock = std::chrono::steady_clock;
    auto recovery = [&] {
        const auto start = Clock::now();
        assert(render() == hash);
        return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
    };
    expect_cancel([](Progress p) { return p.phase != Phase::sampling || p.step == 0; }, render);
    assert(bytes() == warm && session.info().image == warm);
    const auto cancel_ms = recovery();
    job.prompt = "A gold vase";
    fail_launch = true;
    try { render(); assert(false); }
    catch (const std::runtime_error&) {}
    assert(!fail_launch && bytes() == session.info().image);
    expect_oom(0, render);
    assert(bytes() == session.info().image);
    assert(render() != hash);
    job.prompt = "A blue vase";
    assert(render() == hash);
    assert(warm == bytes());
    job.init = root/"bad.png";
    std::ofstream(job.init) << "invalid PNG";
    try { render(); assert(false); }
    catch (const std::invalid_argument&) {}
    job.init.clear();
    assert(bytes() == warm);
    job.sampling.width = 1024;
    expect_oom(1, render);
    job.sampling.width = 512;
    const auto oom_ms = recovery();
    assert(bytes() == warm && session.info().image == warm);
    for (int i = 0; i < 50; ++i) {
        assert(render() == hash);
        assert(bytes() == warm && session.info().image == warm);
    }
    std::ofstream metrics(root/"recovery.json");
    metrics.exceptions(std::ios::failbit | std::ios::badbit);
    metrics << "{\"jobs\":50,\"before_bytes\":" << warm << ",\"after_bytes\":" << bytes()
            << ",\"cancel_retry_ms\":" << cancel_ms << ",\"oom_retry_ms\":" << oom_ms << "}\n";
    metrics.close();
    std::cout << "PASS 50 jobs, " << warm << " resident bytes, zero drift\n";
}

int main(int argc, char** argv) try {
    if (argc != 4) throw std::invalid_argument("usage: test_imagegen_fault_gpu KERNEL_DIR MANIFEST NEW_DIRECTORY");
    const fs::path root = argv[3];
    if (!fs::create_directory(root)) throw std::invalid_argument("Use a new directory");
    runtime_checks(argv[1], root);
    assert(live.empty());
    std::cout << "PASS allocation accounting, resize OOM and recorded queue drain\n";
    magic_checks(argv[2], argv[1], root);
    assert(live.empty());
    std::cout << "PASS failed Magic load, same-key retry and cancellation\n";
    if (fs::exists(fs::path(argv[2]).parent_path() / Anima::profile.manifest)) {
        anima_checks(argv[2], argv[1], root);
        assert(live.empty());
    }
    image_checks(argv[2], argv[1], root);
    assert(live.empty());
    std::cout << "PASS session teardown\n";
} catch (const std::exception& e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
