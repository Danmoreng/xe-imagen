// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Modified for XE Imagen. Only image pipeline entry points are retained.
#include "json_mini.hpp"
namespace xe2::proto {
inline JsonVal jv_str(const std::string& s) { return JsonVal(s); }
inline JsonVal jv_bool(bool b) { return JsonVal(b); }
inline JsonVal jv_int(int64_t n) { return JsonVal(n); }
inline JsonVal jv_obj() { return JsonVal(JsonVal::Map{}); }
}
