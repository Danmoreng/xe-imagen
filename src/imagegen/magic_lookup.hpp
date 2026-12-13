// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace xe2::imagegen::magic_detail {

// A DPAS tile always computes eight rows. Shorten cold runs to save
// attention, normalization and readback work. Track each source separately.
class DraftWindow {
    int width = 7, misses = 0;
public:
    int limit(int budget) const { return std::min(width,budget); }
    void observe(int offered, int accepted) {
        if (accepted >= 2 || accepted == offered) {
            width = std::min(7,width+2);
            misses = 0;
        } else if (accepted == 0 && ++misses >= 2) {
            width = std::max(4,width-1);
            misses = 0;
        } else if (accepted > 0) misses = 0;
    }
};

// Request-local suffix matching. Never index rejected guesses, other jobs,
// or image patches. Keep the search bounded even at the full context limit.
class Lookup {
    using Id = std::int64_t;
    std::vector<Id> history;
public:
    void append(std::span<const Id> tokens) {
        history.insert(history.end(),tokens.begin(),tokens.end());
    }

    std::span<const Id> propose(int limit) const {
        const int n = int(history.size());
        if (n < 2 || limit <= 0) return {};
        int best = 0, end = 0, hits = 0;
        for (int i=n-1; i>=std::max(1,n-8192); --i) {
            if (history[i-1] != history.back()) continue;
            ++hits;
            int length = 1;
            while (length < std::min(16,i) && history[i-1-length] == history[n-1-length])
                ++length;
            if (length <= best) continue;
            best = length;
            end = i;
            if (best == 16) break;
        }
        if (!best || (best == 1 && hits > 4)) return {};
        const int size = std::min({n-end,limit,best == 1 ? 1 : 7});
        int count = 0;
        while (count < size && history[end+count] >= 0 && history[end+count] < 151643) ++count;
        return std::span(history).subspan(end,count);
    }
};
} // namespace xe2::imagegen::magic_detail
