// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Modified for XE Imagen. Only image pipeline entry points are retained.
#include "json_mini.hpp"
namespace xe2::proto {
inline JsonVal jv_str(const std::string& s) {
    JsonVal v;
    v.type = JsonVal::String;
    v.str = s;
    return v;
}

inline JsonVal jv_bool(bool b) {
    JsonVal v;
    v.type = JsonVal::Bool;
    v.b = b;
    return v;
}

inline JsonVal jv_int(int64_t n) {
    JsonVal v;
    v.type = JsonVal::Number;
    v.is_int = true;
    v.i64 = n;
    v.num = (double)n;
    return v;
}

inline JsonVal jv_obj() {
    JsonVal v;
    v.type = JsonVal::Object;
    return v;
}
}
