// SPDX-License-Identifier: Apache-2.0
#include "json_mini.hpp"
#include "regression.hpp"
#include <cassert>

int main() {
    JsonVal value;
    auto valid = [&](const std::string& s) { return JsonParser::try_parse_strict(s, value, true); };
    assert(valid("9223372036854775807") && value.is_int && value.i64 == INT64_MAX);
    assert(valid("-9223372036854775808") && value.i64 == INT64_MIN);
    assert(valid("9007199254740992.0") && value.req_int("seed") == (1LL << 53));
    assert(!valid(R"({"seed":1,"seed":2})"));
    assert(!valid(std::string(130, '[') + std::string(130, ']')));
    assert(valid(R"("\u000a")") && value.str == "\n");
    pending(!valid("999999999999999999999"), "overflowing integer accepted");
    pending(!valid(R"("\x")"), "illegal JSON escape accepted");
    pending(!valid("\"a\nb\""), "raw control character accepted");
}
