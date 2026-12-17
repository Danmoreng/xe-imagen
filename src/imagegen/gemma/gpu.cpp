// SPDX-License-Identifier: Apache-2.0
#include "engine.hpp"
#include "../device_buffer.hpp"
#include "vram_reserve.hpp"
#include <sys/ioctl.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <algorithm>
namespace xe2::imagegen::gemma {
namespace {
// Linux xe UAPI, DRM_IOCTL_XE_DEVICE_QUERY / MEM_REGIONS. Use the fixed
// ioctl layout so building only requires the Level Zero core headers.
struct QueryMemory {
    uint64_t extensions = 0;
    uint32_t query = 1, size = 0;
    uint64_t data = 0, reserved[2]{};
};
struct Region {
    uint16_t kind, instance;
    uint32_t page;
    uint64_t total, used, visible, visibleUsed, reserved[6];
};
static_assert(sizeof(QueryMemory) == 40 && sizeof(Region) == 88);
uint64_t available(L0Runtime &rt) {
    ze_pci_ext_properties_t pci{};
    pci.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
    ze_check(zeDevicePciGetPropertiesExt(rt.device_, &pci), "Gemma PCI address");
    auto b = pci.address;
    char path[128];
    std::snprintf(path, sizeof path, "/sys/bus/pci/devices/%04x:%02x:%02x.%x/drm", b.domain, b.bus, b.device,
                  b.function);
    for (const auto &e : std::filesystem::directory_iterator(path)) {
        auto name = e.path().filename().string();
        if (!name.starts_with("renderD"))
            continue;
        int fd = open(("/dev/dri/" + name).c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0)
            continue;
        struct {
            uint32_t count, pad;
            Region regions[16];
        } data{};
        QueryMemory q;
        constexpr auto cmd = _IOWR('d', 0x40, QueryMemory);
        bool ok = ioctl(fd, cmd, &q) == 0 && q.size >= 8 && q.size <= sizeof(data);
        q.data = reinterpret_cast<uintptr_t>(&data);
        ok = ok && ioctl(fd, cmd, &q) == 0;
        close(fd);
        if (!ok || data.count > 16 || 8 + data.count * sizeof(Region) > q.size)
            continue;
        for (unsigned i = 0; i < data.count; i++) {
            auto &r = data.regions[i];
            if (r.kind == 1 && r.total >= r.used)
                return r.total - r.used;
        }
    }
    throw std::runtime_error("Cannot determine free Xe VRAM");
}
int adapter() {
    auto devices = L0Runtime::probe_devices();
    for (int i = 0; i < int(devices.size()); i++)
        if (devices[i].support.supported())
            return i;
    throw std::runtime_error("No Battlemage device for Gemma");
}
struct Gpu final : Backend {
    L0Runtime rt{adapter()};
    ze_module_handle_t module;
    DeviceBuffer slots[Slots], cast;
    std::unordered_map<const void *, DeviceBuffer> weights;
    Gpu() {
        require(rt.support_.supported() && !rt.allow_kernel_spills_, "Expected spill-free Battlemage");
        // ~620 MiB weights (lookup stays on host), scratch, device heap and
        // headroom for resizing buffers. Include Studio and other processes.
        constexpr size_t budget = 1280ull << 20;
        rt.check_vram_budget(budget, "Gemma");
        require(available(rt) >= budget + vram_reserve_bytes(), "Insufficient free VRAM for Gemma");
#ifdef XE_EMBEDDED_ASSETS
        module = rt.load_module("@embedded", "gemma");
#else
        module = rt.load_module("kernels/build", "gemma");
#endif
    }
    ze_kernel_handle_t kernel(const char *name) { return rt.get_kernel(module, name); }
    void *weight(const Tensor &tensor) {
        auto &w = weights[tensor.data];
        if (!w.size()) {
            size_t bytes = tensor.bf16 ? 2 : 4;
            for (auto d : tensor.shape)
                bytes *= d;
            DeviceBuffer tmp(rt, bytes);
            rt.h2d(tmp.get(), tensor.data, bytes);
            w = std::move(tmp);
        }
        return w.get();
    }
    float *buffer(Slot id, size_t n) override {
        auto &a = slots[id];
        if (a.size() < 4 * n)
            a = DeviceBuffer(rt, 4 * n);
        return a.get<float>();
    }
    void upload(float *x, std::span<const float> a) override {
        L0Runtime::DmaUnwindGuard guard(rt);
        rt.h2d(x, a.data(), a.size_bytes());
        rt.sync();
    }
    void download(std::span<float> a, const float *x) override {
        L0Runtime::DmaUnwindGuard guard(rt);
        rt.d2h(a.data(), x, a.size_bytes());
        rt.sync();
    }
    void linear(float *dst, const float *x, const Tensor &w, int rows) override {
        int k = int(w.shape[0]), n = int(w.shape[1]);
        require(k % 128 == 0 && n % 64 == 0, "Invalid Gemma tile");
        size_t bytes = 2ull * rows * k;
        if (cast.size() < bytes)
            cast = DeviceBuffer(rt, bytes);
        rt.launch(kernel("eg_cast"), rows * k / 128, 1, 1, 128, 1, 1, x, cast.get());
        rt.launch(kernel("eg_linear"), n / 64, (rows + 63) / 64, 1, 128, 1, 1, cast.get(), weight(w), dst,
                  rows, n, k);
    }
    void norm(float *dst, const float *x, int rows, int d, const Tensor *gain, const float *residual,
              float scale, float pre) override {
        rt.launch(kernel("eg_norm"), rows, 1, 1, 64, 1, 1, dst, x, gain ? weight(*gain) : nullptr, residual,
                  d, scale, pre);
    }
    struct Rope {
        int rows = 0, grid = 0;
        DeviceBuffer table;
    };
    Rope tables[3];
    void rotate(float *x, int rows, int heads, int dim, int grid) override {
        require((heads * dim) % 128 == 0, "Invalid Gemma rotary tile");
        auto &cache = tables[grid ? 0 : dim == 256 ? 1 : 2];
        if (cache.rows != rows || cache.grid != grid) {
            auto table = rope_table(rows, dim, grid);
            DeviceBuffer tmp(rt, table.size() * 4);
            upload(tmp.get<float>(), table);
            cache.table = std::move(tmp);
            cache.rows = rows;
            cache.grid = grid;
        }
        rt.launch(kernel("eg_rope"), rows * heads * dim / 128, 1, 1, 64, 1, 1, x, heads, dim, grid,
                  cache.table.get());
    }
    void attention(float *dst, const float *q, const float *k, const float *v, int rows, int heads, int dim,
                   int kv) override {
        require(rows <= 2520, "Too many Gemma attention rows");
        rt.launch(kernel("eg_attention"), rows * heads, 1, 1, std::min(dim, 128), 1, 1, dst, q, k, v, rows,
                  heads, dim, kv);
    }
    void gate(float *dst, const float *factor, int rows, int width, int stride) override {
        require(width % 128 == 0, "Invalid Gemma gate tile");
        rt.launch(kernel("eg_gate"), rows * width / 128, 1, 1, 128, 1, 1, dst, factor, width, stride);
    }
    void patches(float *dst, const float *x, const Tensor &w, const Tensor &pos, int cols,
                 int rows) override {
        rt.launch(kernel("eg_patches"), cols * rows * 6, 1, 1, 128, 1, 1, dst, x, weight(w), weight(pos),
                  cols);
    }
    void pool(float *dst, const float *x, int cols, int rows) override {
        rt.launch(kernel("eg_pool"), cols * rows / 9 * 6, 1, 1, 128, 1, 1, dst, x, cols);
    }
};
} // namespace
std::unique_ptr<Backend> gpu() { return std::make_unique<Gpu>(); }
} // namespace xe2::imagegen::gemma
