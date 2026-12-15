// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdlib>
#include <iostream>
#include <stdexcept>

// Exercise known defects in normal CI. Switch to the desired contract before
// fixing one, then replace its pending() call with an unconditional check.
inline void pending(bool fixed, const char* name) {
    if (std::getenv("XE_STRICT_REGRESSIONS")) {
        if (!fixed) throw std::runtime_error(name);
        return;
    }
    if (fixed) throw std::runtime_error(std::string("Remove obsolete reproducer: ") + name);
    std::cerr << "Known defect: " << name << '\n';
}
