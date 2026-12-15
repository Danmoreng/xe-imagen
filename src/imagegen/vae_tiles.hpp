// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "flux2_vae_geometry.hpp"
#include <algorithm>

namespace xe2::imagegen {

// All extents are in output pixels. Split on the model's 16-pixel grid.
// Balance the last strip so even extreme aspect ratios have no thin tails.
struct VaeTiles {
    static constexpr int full_pixels = 2048 * 2048;
    static constexpr int edge = 1536;
    struct Span {
        int start, length, overlap = 128;
        float weight(int at, int limit, int scale = 1) const {
            auto ramp = [this,scale](int d) {
                // Ignore the outer 16 pixels at internal convolution borders.
                float x = std::clamp((d + 0.5f*scale - 16) / (overlap - 32), 0.f, 1.f);
                return x*x*(3-2*x);
            };
            if (start && at < overlap) return ramp(at);
            if (start + length < limit && length-at <= overlap) return ramp(length-scale-at);
            return 1;
        }
    };
    std::vector<Span> x, y;
    int capacity = 0;
    int count() const { return int(x.size()*y.size()); }

    VaeTiles(int w, int h, bool wide = false) {
        (void)Flux2VaeGeometry(w,h);
        auto split = [wide,tiled=w*h>full_pixels](int n) {
            if (!tiled || n <= (wide ? 2048 : edge)) return std::vector<Span>{{0,n}};
            std::vector<Span> spans;
            // FLUX reserves a 2048-square workspace. Use its extra context
            // to blend tile-local normalization in smooth areas such as sky.
            // Limit overlap to one stride so opposing ramps never intersect.
            constexpr int step = edge-128;
            const int count = wide ? (n+edge-1)/edge : (n-128+step-1)/step;
            const int overlap = wide ? std::min(n/(count+1), (count*2048-n)/(count-1))/16*16 : 128;
            const int units = (n-overlap)/16;
            for (int i=0; i<count; ++i) {
                const int start = (i*units/count)*16;
                const int end = ((i+1)*units/count)*16 + overlap;
                spans.push_back({start,end-start,overlap});
            }
            return spans;
        };
        x = split(w);
        y = split(h);
        for (auto col : x)
            for (auto row : y) capacity = std::max(capacity, col.length*row.length);
    }
};
} // namespace xe2::imagegen
