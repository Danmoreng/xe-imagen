// SPDX-License-Identifier: Apache-2.0
#include "json_mini.hpp"
#include <stdexcept>
#include <cassert>

int main() {
    JsonVal value;
    auto valid = [&](const std::string& s) { return JsonParser::try_parse_strict(s, value, true); };
    assert(valid("9223372036854775807") && value.is_int() && value.as_int() == INT64_MAX);
    assert(valid("-9223372036854775808") && value.as_int() == INT64_MIN);
    assert(valid("9007199254740992.0") && value.req_int("seed") == (1LL << 53));
    assert(!valid(R"({"seed":1,"seed":2})"));
    assert(!valid(std::string(130, '[') + std::string(130, ']')));
    assert(valid(R"("\u000a")") && value.as_str() == "\n");
    static_assert(sizeof(JsonVal) <= 64);
    assert(!valid("999999999999999999999"));
    assert(!valid("9223372036854775808"));
    assert(!valid("-9223372036854775809"));
    assert(!valid(R"("\x")") && !valid(R"("\a")") && !valid(R"("\'")"));
    for (int c = 0; c < 32; ++c) assert(!valid(std::string("\"a") + char(c) + "\""));
    assert(valid("9007199254740994.0") && !value.is_integral_number());
    try { value.as_str(); assert(false); }
    catch (const std::runtime_error&) {}
}
