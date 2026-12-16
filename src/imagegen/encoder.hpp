// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "device.hpp"
#include <string_view>

namespace xe2::imagegen {
enum class QwenTower { vl4b, vl8b };
std::vector<float> encode_qwen3vl(QwenTower tower, GpuContext& gpu, const RowArena& arena, const SafetensorsStore& encoder,
                                  std::span<const int64_t> ids, const Weights* cache = nullptr,
                                  std::string_view mode = "tiled");
} // namespace xe2::imagegen
