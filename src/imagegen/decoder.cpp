// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for the standalone XE Imagen runtime.
#include "decoder.hpp"
#include "vae_tiles.hpp"
#include "progress.hpp"
#include <type_traits>
#include "host_util.hpp"

namespace xe2::imagegen {
void Decoder::resize(int pixels) {
    if (pixels == capacity) return;
    if (pixels < 256*256 || pixels > VaeTiles::full_pixels) throw std::invalid_argument("invalid VAE workspace dimensions");
    // A failed resize must be retriable even at the previous resolution.
    capacity = 0;
    h = a = b = nullptr;
    sums = nullptr;
    for (auto& frame : frames) frame.reset();
    sums_storage.reset();
    const auto bytes = size_t(pixels)*512;
    DeviceBuffer next_h(l0_, bytes), next_a(l0_, bytes), next_b(l0_, bytes);
    sums_storage = DeviceBuffer(l0_, size_t(pixels+512)*2*sizeof(float));
    frames[0] = std::move(next_h);
    frames[1] = std::move(next_a);
    frames[2] = std::move(next_b);
    h = frames[0].get<Word>();
    a = frames[1].get<Word>();
    b = frames[2].get<Word>();
    sums = sums_storage.get();
    capacity = pixels;
}

void Decoder::preload() {
    branch.clear();
    for (const auto& [key,t] : source.tensors()) {
        if (!key.starts_with("encoder.") && !key.starts_with("decoder.")) continue;
        if (t.shape.size()!=1 && t.shape.size()!=4) throw std::runtime_error("invalid VAE shape");
        weight(key,t.shape);
    }
}
namespace {
constexpr int tile_pixels = 128*128;
constexpr int tile_elements = tile_pixels*9*512;
}

Decoder::Decoder(GpuContext& device, const SafetensorsStore& vae, int max_pixels)
    : gpu(device), l0_(device.l0_), source(vae) {
    if (max_pixels < 256*256 || max_pixels > VaeTiles::full_pixels)
        throw std::invalid_argument("invalid VAE workspace dimensions");
    columns = l0_.get_kernel(gpu.image, "id46_columns");
    spatial = l0_.get_kernel(gpu.image, "id46_spatial");
    statistics = l0_.get_kernel(gpu.image, "id46_statistics");
    normalize = l0_.get_kernel(gpu.image, "id46_group_norm8");
    bias = l0_.get_kernel(gpu.image, "id46_bias");
    transpose = l0_.get_kernel(gpu.image, "id46_transpose_v");
    resize(max_pixels);
    tile_storage = DeviceBuffer(l0_, tile_elements*2);
    stats_storage = DeviceBuffer(l0_, 32*2*sizeof(float));
    tile = tile_storage.get<Word>();
    stats = stats_storage.get();
}

// Checkpoint OIHW -> row-major [out, kernel_y, kernel_x, in]. Convert
// only the requested tensors. Encoder and decoder cache keys are disjoint.
void* Decoder::weight(const std::string& suffix, const Shape& dims) {
    const auto name = branch + suffix;
    if (auto it = weights.find(name); it != weights.end()) return it->second;
    const auto& t = source.get(name);
    if (t.dtype != "F32" || t.shape != dims || t.file_off % 4)
        throw std::invalid_argument("invalid VAE tensor " + name);
    auto* data = reinterpret_cast<const float*>(t.data);
    const int taps = dims.size() == 1 ? 1 : int(dims[2] * dims[3]);
    const int channels = dims.size() == 1 ? 1 : int(dims[1]);
    const int stride = channels == 3 && taps == 9 ? 32 : taps*channels;
    std::vector<Word> w(dims[0]*stride);
    for (int n = 0; n < dims[0]; ++n)
        for (int i = 0; i < taps; ++i)
            for (int c = 0; c < channels; ++c) {
                const auto x = f32_to_bf16_rn(data[(n*channels+c)*taps+i]);
                if (!std::isfinite(from_bf16(x))) throw std::runtime_error("nonfinite VAE tensor");
                w[n*stride + i*channels+c] = x;
            }
    DeviceBuffer storage(l0_, w.size()*2);
    void* dst = storage.get();
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(dst, w.data(), w.size()*2);
    l0_.sync();
    gpu.transferred += w.size()*2;
    weights.emplace(name, dst);
    return storage.release();
}

void Decoder::conv(const std::string& name, Word* x, Word* y, Grid grid, int in, int out,
                   int kernel, int mode, Word* residual) {
    auto* w = weight(name+".weight", {out,in,kernel,kernel});
    auto* offset = weight(name+".bias", {out});
    const int k = in == 3 ? 32 : kernel*kernel*in;
    const int n = grid.size();
    // Consume NHWC directly on the B70. The RGB input and narrow latent
    // output still use the original padded projection. The residual is
    // read in the epilogue after rounding the dot product and the bias.
    if (gpu.packed && kernel == 3 && in%32 == 0 && (out%128 == 0 || out == 3)) {
        const bool rgb = out == 3;
        const auto* entry = rgb ? "id46_rgb_xmx" : mode > 0 ? "id46_expand_xmx" :
                            mode < 0 ? "id46_reduce_xmx" : "id46_conv3_xmx";
        const int strip = rgb ? 1024 : 256;
        l0_.launch(l0_.get_kernel(gpu.image,entry), rgb ? 1 : out/128, (grid.w+strip-1)/strip,
                   grid.h, 256,1,1, x,w,y,offset,residual,grid.w,grid.h,in,out);
        return;
    }
    for (int start = 0; start < n; start += tile_pixels) {
        const int count = std::min(tile_pixels, n-start);
        auto* src = x;
        if (kernel == 3) {
            const int work = in == 3 ? count : count*k/8;
            l0_.launch(columns, (work+255)/256,1,1, 256,1,1, x,tile,start,grid.w,grid.h,in,mode,count);
            src = tile;
        } else src += size_t(start)*in;
        gpu.gemm(src, w, y + size_t(start)*out, count, out, k);
    }
    const auto elements = size_t(n)*out;
    if (elements > UINT32_MAX) throw std::overflow_error("VAE bias element count");
    l0_.launch(bias, (elements+255)/256,1,1, 256,1,1, y,offset,residual ? residual : y,out,
               int(residual != nullptr),uint32_t(elements));
}

void Decoder::norm(const std::string& name, Word* src, Word* dst, Grid grid, int channels, int silu) {
    if (channels != 128 && channels != 256 && channels != 512)
        throw std::invalid_argument("Unsupported VAE group norm channel count");
    auto* gain = weight(name+".weight", {channels});
    auto* offset = weight(name+".bias", {channels});
    const int n = grid.size(), parts = (n+255)/256;
    l0_.launch(spatial, channels/64,parts,1, 64,1,1, src,sums,channels,n);
    l0_.launch(statistics, 32,1,1, 256,1,1, sums,stats,parts,channels,n);
    l0_.launch(normalize, channels/128,(n+7)/8,1, 128,1,1, src,dst,stats,gain,offset,channels,silu,n);
}

void Decoder::residual(const std::string& name, Grid grid, int in, int out) {
    norm(name+".norm1", h, a, grid, in);
    conv(name+".conv1", a, b, grid, in, out, 3);
    norm(name+".norm2", b, a, grid, out);
    if (in == out) {
        conv(name+".conv2", a, b, grid, out, out, 3, 0, h);
        std::swap(h,b);
    } else {
        conv(name+".nin_shortcut", h, b, grid, in, out, 1);
        conv(name+".conv2", a, h, grid, out, out, 3, 0, b);
    }
}

void Decoder::attention(Grid grid) {
    constexpr int width = 512;
    const int count = grid.size(), stride = (count+31)/32*32;
    const int batch = std::min(2048, tile_elements/stride);
    Word *q=b, *k=q+stride*width, *v=k+stride*width, *vt=v+stride*width;
    norm("mid.attn_1.norm", h, a, grid, width, 0);
    conv("mid.attn_1.q", a, q, grid, width, width, 1);
    conv("mid.attn_1.k", a, k, grid, width, width, 1);
    conv("mid.attn_1.v", a, v, grid, width, width, 1);
    l0_.launch(transpose, width/64,stride,1, 64,1,1, v,vt,count,stride);
    gpu.vae_attention(q, k, vt, a, tile, count, width, stride, batch);
    conv("mid.attn_1.proj_out", a, b, grid, width, width, 1, 0, h);
    std::swap(h,b);
}

namespace {
// The VAE uses 32-channel NHWC latents at 1/8 scale. Only the VAE is
// spatially partitioned. The transformer always sees the full image.
template<class T, class Run>
std::vector<uint16_t> tiled_vae(std::span<const T> input, int w, int h, int capacity, Run run, bool wide = false) {
    constexpr bool decode = std::is_same_v<T,uint16_t>;
    constexpr int in_scale = decode ? 8 : 1, out_scale = decode ? 1 : 8;
    constexpr int in_c = decode ? 32 : 3, out_c = decode ? 3 : 32;
    const VaeTiles grid(w,h,wide);
    if (input.size()!=size_t(w/in_scale)*(h/in_scale)*in_c || grid.capacity>capacity)
        throw std::invalid_argument("invalid VAE input or workspace");
    if (grid.count()==1) return run(input,w,h);

    const int stride = w/out_scale;
    std::vector<float> joined(size_t(stride)*(h/out_scale)*out_c);
    std::vector<T> patch;
    int done = 0;
    for (auto y : grid.y) for (auto x : grid.x) {
        ObserveJob::report(decode ? Phase::decoding : Phase::encoding,done++,grid.count());
        const int row = x.length/in_scale*in_c;
        patch.resize(size_t(row)*(y.length/in_scale));
        for (int i=0; i<y.length/in_scale; ++i) {
            const size_t base = ((y.start/in_scale+i)*(w/in_scale)+x.start/in_scale)*in_c;
            std::copy_n(input.data()+base,row,patch.data()+size_t(i)*row);
        }
        const auto output = run(std::span<const T>(patch),x.length,y.length);
        const int cols = x.length/out_scale;
        for (int j=0; j<y.length/out_scale; ++j) {
            const float wy = y.weight(j*out_scale,h,out_scale);
            const auto* src = output.data()+j*cols*out_c;
            auto* dst = joined.data()+((y.start/out_scale+j)*stride+x.start/out_scale)*out_c;
            for (int i=0; i<cols; ++i) {
                const float weight = wy*x.weight(i*out_scale,w,out_scale);
                for (int c=0; c<out_c; ++c) dst[i*out_c+c] += weight*from_bf16(src[i*out_c+c]);
            }
        }
    }
    std::vector<uint16_t> result(joined.size());
    std::transform(joined.begin(),joined.end(),result.begin(),[](float v){return f32_to_bf16_rn(v);});
    return result;
}
} // namespace

std::vector<uint16_t> Decoder::decode(std::span<const Word> input, int w, int height, bool wide) {
    return tiled_vae(input,w,height,capacity,[&](auto data,int width,int hgt) {
        return decode_tile(data,width,hgt);
    },wide);
}

std::vector<uint16_t> Decoder::encode_rgb(std::span<const float> input, int w, int height) {
    return tiled_vae(input,w,height,capacity,[&](auto data,int width,int hgt) {
        return encode_tile(data,width,hgt);
    });
}

std::vector<uint16_t> Decoder::decode_tile(std::span<const Word> input, int w, int height) {
    Flux2VaeGeometry shape(w,height);
    if (input.size() != shape.latent_elements() || w*height > capacity)
        throw std::invalid_argument("invalid VAE decode size");
    branch = "decoder.";
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(h, input.data(), input.size_bytes());
    l0_.sync();
    gpu.transferred += input.size_bytes();
    Grid grid{w/8, height/8};
    conv("post_quant_conv", h, a, grid, 32, 32, 1);
    conv("conv_in", a, h, grid, 32, 512, 3);
    residual("mid.block_1", grid, 512, 512);
    attention(grid);
    residual("mid.block_2", grid, 512, 512);
    int channels = 512;
    for (int level = 3; level >= 0; --level) {
        const auto prefix = "up." + std::to_string(level) + ".";
        const int out = std::min(512, 128 << level);
        for (int i = 0; i < 3; ++i) {
            residual(prefix+"block."+std::to_string(i), grid, channels, out);
            channels = out;
        }
        if (level) {
            grid = {grid.w*2, grid.h*2};
            conv(prefix+"upsample.conv", h, a, grid, channels, channels, 3, 1);
            std::swap(h,a);
        }
    }
    norm("norm_out", h, a, grid, channels);
    conv("conv_out", a, b, grid, channels, 3, 3);
    std::vector<Word> rgb(w*height*3);
    L0Runtime::DmaUnwindGuard readback(l0_);
    l0_.d2h(rgb.data(), b, rgb.size()*2);
    l0_.sync();
    return rgb;
}

std::vector<uint16_t> Decoder::encode_tile(std::span<const float> rgb, int w, int height) {
    Flux2VaeGeometry shape(w,height);
    if (w*height > capacity || rgb.size() != size_t(w)*height*3)
        throw std::invalid_argument("invalid VAE encode size");
    branch = "encoder.";
    std::vector<Word> input(rgb.size());
    for (size_t i = 0; i < rgb.size(); ++i)
        input[i] = f32_to_bf16_rn(rgb[i]*2-1);
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(a, input.data(), input.size()*2);
    l0_.sync();
    gpu.transferred += input.size()*2;
    Grid grid{w,height};
    conv("conv_in", a, h, grid, 3, 128, 3);
    int channels = 128;
    for (int level = 0; level < 4; ++level) {
        const auto prefix = "down." + std::to_string(level) + ".";
        const int out = std::min(512, 128 << level);
        for (int i = 0; i < 2; ++i) {
            residual(prefix+"block."+std::to_string(i), grid, channels, out);
            channels = out;
        }
        if (level < 3) {
            grid = {grid.w/2,grid.h/2};
            conv(prefix+"downsample.conv", h, a, grid, channels, channels, 3, -1);
            std::swap(h,a);
        }
    }
    residual("mid.block_1", grid, 512, 512);
    attention(grid);
    residual("mid.block_2", grid, 512, 512);
    norm("norm_out", h, a, grid, channels);
    conv("conv_out", a, h, grid, channels, 64, 3);
    conv("quant_conv", h, b, grid, 64, 64, 1);
    std::vector<Word> moments(grid.size()*64), mean(shape.latent_elements());
    L0Runtime::DmaUnwindGuard readback(l0_);
    l0_.d2h(moments.data(), b, moments.size()*2);
    l0_.sync();
    for (int i = 0; i < grid.size(); ++i)
        std::copy_n(moments.data()+i*64,32,mean.data()+i*32);
    return mean;
}
} // namespace xe2::imagegen
