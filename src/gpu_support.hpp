// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace xe2 {
// Classify the device independently of job geometry. Each model must still
// admit the actual workload against both VRAM and single-allocation limits.
struct GpuSupport {
    const char* arch = "";
    const char* tier = "unsupported";
    const char* reason = "No accessible Level Zero GPU";
    constexpr bool supported() const { return arch[0] != 0; }
};

constexpr GpuSupport battlemage(uint32_t vendor, uint32_t device, uint32_t ip = 0) {
    if (vendor != 0x8086) return {"", "unsupported", "An Intel GPU is required"};
    const auto major = ip >> 22, minor = (ip >> 14) & 255;
    const auto group = device & 0xfff0;
    // Some loader versions do not expose the IP extension. Never override
    // an explicit non-Battlemage architecture with a PCI range guess.
    if ((major == 20 && minor == 1) || (!ip && (group == 0xe200 || group == 0xe210)))
        return {"bmg_g21", "experimental", "Battlemage G21 needs physical validation"};
    if ((major == 20 && minor == 2) || (!ip && group == 0xe220)) {
        if (device == 0xe223) return {"bmg_g31", "verified", "Arc Pro B70 validated on hardware"};
        return {"bmg_g31", "experimental", "This Battlemage G31 device needs physical validation"};
    }
    return {"", "unsupported", "Expected Intel Battlemage G21 or G31"};
}

constexpr GpuSupport gpu_support(uint32_t vendor, uint32_t device, uint32_t ip, uint64_t bytes, uint64_t max_alloc) {
    auto hardware = battlemage(vendor, device, ip);
    if (hardware.supported() && (!bytes || !max_alloc))
        return {"", "unsupported", "Missing device memory or allocation limits"};
    return hardware;
}
} // namespace xe2
