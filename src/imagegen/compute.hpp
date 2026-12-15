// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for XE Imagen to access tensor metadata in the owning store.
#pragma once
#include "convrot.hpp"
#include "device.hpp"
#include <string_view>

namespace xe2::imagegen {
inline void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

inline const TensorView& tensor(const SafetensorsStore& store, const std::string& name,
                         const char* dtype, const Shape& shape) {
    const auto& t = store.get(name);
    if ((t.dtype == "I64" && t.file_off % 8) || t.dtype != dtype || t.shape != shape || (t.dtype == "F32" && t.file_off % 4) ||
        (t.dtype == "BF16" && t.file_off % 2))
        throw std::runtime_error("incompatible denoiser tensor " + name);
    return t;
}

template<class T>
std::span<const T> view(const TensorView& t) {
    return {reinterpret_cast<const T*>(t.data), t.nbytes/sizeof(T)};
}

} // namespace xe2::imagegen
