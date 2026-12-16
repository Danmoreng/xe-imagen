// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include <cstdint>

namespace xe2 {


enum class KernelSpillCreateAction {
    None,
    FailAtCreate,
    FailAtFirstDispatch,
};

// Required kernels are part of the selected execution path and fail when created. Optional kernels
// are probed for feature/variant availability, so creation is allowed but the first actual dispatch
// fails closed. This avoids false positives for a probed kernel that is never selected.
inline KernelSpillCreateAction kernel_spill_create_action(uint32_t spill_mem_size,
                                                          bool optional_kernel,
                                                          bool override_enabled) {
    if (spill_mem_size == 0 || override_enabled) return KernelSpillCreateAction::None;
    return optional_kernel ? KernelSpillCreateAction::FailAtFirstDispatch
                           : KernelSpillCreateAction::FailAtCreate;
}

inline bool kernel_spill_blocks_dispatch(uint32_t spill_mem_size, bool override_enabled) {
    return spill_mem_size != 0 && !override_enabled;
}

}  // namespace xe2
