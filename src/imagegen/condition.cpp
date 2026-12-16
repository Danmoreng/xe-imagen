// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for the standalone XE Imagen runtime.

#include "condition.hpp"

namespace xe2::imagegen {
Condition condition(IdeogramDevice& gpu, const SafetensorsStore& source,
                    const SafetensorsStore* refs, const BlockFixture* f,
                    std::span<const float> sigma, std::span<const float> encoded,
                    std::span<const uint16_t> reference, Condition retained, bool adaptive) {
    constexpr int features = 13*4096, bottleneck = 512;
    constexpr int mod_width = 4*hidden, stride = layers*mod_width;
    const int text_rows = encoded.empty() ? imagegen::text_rows : int(encoded.size()/features);
    check_text_rows(text_rows);
    const size_t caption_size = text_rows*hidden;
    if (refs) validate_sigmas(sigma);
    check(!sigma.empty(), "missing timestep grid");
    const int steps = int(sigma.size()) - int(sigma.back() == 0);
    check(steps > 0 && steps <= 600, "invalid evaluation count");
    check((refs == nullptr) == (f == nullptr), "incomplete conditioning reference");
    const bool project_caption = !retained.caption;
    const bool project_time = !retained.mods || adaptive;
    check(bool(retained.mods) == bool(retained.last), "partial timestep conditioning");
    check(!refs || (project_caption && project_time), "validation requires freshly computed projections");
    check(!adaptive || (steps == 3 && !refs && retained.mods && retained.caption), "invalid adaptive conditioning");
    if (encoded.empty() && project_caption) {
        check(refs != nullptr, "missing Qwen conditioning");
        encoded = view<float>(tensor(*refs, "conditioning", "F32", {1,text_rows,features}));
    }
    check(!project_caption || encoded.size() == size_t(text_rows)*features,
          "incorrect compact conditioning shape");
    for (float v : encoded) check(std::isfinite(v), "nonfinite Qwen conditioning");

    auto& l0_ = gpu.l0_;
    auto time_kernel = l0_.get_kernel(gpu.image, "id46_time");
    auto normalize = l0_.get_kernel(gpu.image, "id46_caption_norm");
    auto project = l0_.get_kernel(gpu.image, "id46_cond_project");
    auto roles = l0_.get_kernel(gpu.image, "id46_caption_roles");
    auto convert = l0_.get_kernel(gpu.image, "id46_convrot");

    const int ref_rows = int(reference.size()/512);
    check(reference.size()%512 == 0 && ref_rows <= 20480, "invalid reference token shape");
    Condition result = retained;
    DeviceBuffer mods(l0_, result.mods ? 0 : 2ULL*steps*stride);
    DeviceBuffer last(l0_, result.last ? 0 : 2ULL*steps*hidden);
    DeviceBuffer caption(l0_, project_caption ? 2ULL*(caption_size+ref_rows*hidden) : 0);
    if (!result.mods) {
        result.mods = mods.get<uint16_t>();
        result.last = last.get<uint16_t>();
    }
    if (project_caption) result.caption = caption.get();
    auto commit = [&] {
        mods.release();
        last.release();
        caption.release();
        return result;
    };
    // QKV is idle during setup. Two thirds hold one matrix or a caption
    // projection panel. The remaining third stages biases, codes and scales.
    constexpr int panel = 576;
    constexpr size_t section = size_t(image_rows)*hidden;
    static_assert(hidden % panel == 0 && panel % 64 == 0);
    static_assert(panel*features <= 2*section && hidden*hidden <= 2*section);
    static_assert(mod_width*(2+bottleneck+4) <= 2*section);

    auto* matrix = gpu.qkv;
    auto* bias = matrix + 2*section;
    auto* codes = bias + mod_width;
    auto* scales = codes + mod_width*bottleneck/2;

    L0Runtime::DmaUnwindGuard guard(l0_);
    auto copy = [&](std::span<const float> values) {
        l0_.h2d(gpu.h, values.data(), values.size_bytes());
        l0_.sync();
        gpu.transferred += values.size_bytes();
    };
    // Share the staging layout with CLI generation. Studio can source these
    // panels from the GPU without reading the full matrices over PCIe again.
    auto stage = [&](const TensorView& t, void* dst, size_t offset = 0) {
        auto it = gpu.conditioning.find(t.data-offset);
        if (it == gpu.conditioning.end()) gpu.upload(source,t,dst);
        else l0_.d2d(dst,static_cast<uint8_t*>(it->second)+offset,t.nbytes);
    };
    auto affine = [&](const std::string& key, const uint16_t* x, uint16_t* out,
                      int rows, int cols, int width, int mode) {
        const auto& w = tensor(source, key+".weight", "BF16", {cols,width});
        stage(tensor(source, key+".bias", "BF16", {cols}), bias);
        const int tile = width == features ? panel : cols;
        check(cols % tile == 0 && tile % 64 == 0 && size_t(tile)*width <= 2*section,
              "invalid conditioning matrix panel");
        for (int j = 0; j < cols; j += tile) {
            auto part = w;
            const size_t offset = size_t(j)*width*sizeof(uint16_t);
            part.file_off += offset;
            part.data += offset;
            part.nbytes = size_t(tile)*width*sizeof(uint16_t);
            stage(part, matrix, offset);
            l0_.launch(project, tile/64, (rows+15)/16, 1, 64,1,1,
                       x, matrix, bias+j, out+j, rows, tile, width, cols, mode);
        }
    };

    if (project_caption) {
        // Captions use the zero indicator of both two-row embeddings.
        // Long captions can exceed a single DiT workspace. Reclaim both
        // extra buffers immediately after the caption projection.
        const auto bytes = encoded.size_bytes();
        DeviceBuffer raw_storage(l0_, bytes > 2*section ? bytes : 0);
        DeviceBuffer norm_storage(l0_, bytes/2 > 2*section ? bytes/2 : 0);
        auto* raw = raw_storage.get() ? raw_storage.get() : gpu.h;
        auto* norm = norm_storage.get() ? norm_storage.get<uint16_t>() : gpu.a;
        l0_.h2d(raw, encoded.data(), bytes);
        l0_.sync();
        gpu.transferred += bytes;
        stage(tensor(source, "llm_cond_norm.weight", "BF16", {features}), matrix);
        l0_.launch(normalize, text_rows,1,1, 256,1,1, raw, matrix, norm);
        affine("llm_cond_proj", norm, static_cast<uint16_t*>(result.caption), text_rows, hidden, features, 0);
        stage(tensor(source, "embed_image_indicator.weight", "BF16", {2,hidden}), matrix);
        stage(tensor(source, "reference_latent_indicator.weight", "BF16", {2,hidden}), bias);
        l0_.launch(roles, caption_size/256,1,1, 256,1,1, result.caption, matrix, bias);

        raw_storage.reset();
        norm_storage.reset();

        if (ref_rows) {
            auto* dst = static_cast<uint16_t*>(result.caption) + caption_size;
            l0_.h2d(gpu.a,reference.data(),reference.size_bytes());
            l0_.sync();
            gpu.transferred += reference.size_bytes();
            affine("ref_latent_proj",gpu.a,dst,ref_rows,hidden,512,0);
            stage(tensor(source, "embed_image_indicator.weight", "BF16", {2,hidden}), matrix);
            stage(tensor(source, "reference_latent_indicator.weight", "BF16", {2,hidden}), bias);
            l0_.launch(roles, ref_rows*hidden/256,1,1, 256,1,1, dst,matrix,bias+hidden);
        }
    }

    if (!project_time) {
        l0_.sync();
        return commit();
    }

    // All evaluations share weights. The last projection consumes a
    // second SiLU of adaln_proj, while the 34 blocks consume the first.
    copy(sigma);
    l0_.launch(time_kernel, hidden/512,steps,1, 256,1,1, gpu.h, gpu.a);
    affine("t_embedding.mlp_in", gpu.a, gpu.h, steps, hidden, hidden, 1);
    affine("t_embedding.mlp_out", gpu.h, gpu.a, steps, hidden, hidden, 0);
    affine("adaln_proj", gpu.a, gpu.h, steps, bottleneck, hidden, 2);
    affine("final_layer.adaln_modulation", gpu.h + steps*bottleneck, result.last,
           steps, hidden, bottleneck, 0);

    for (int i = 0; i < layers; ++i) {
        const auto key = "layers." + std::to_string(i) + ".adaln_modulation.";
        const auto meta = tensor(source, key+"comfy_quant", "U8", {72});
        const auto format = ConvRot::parse({reinterpret_cast<const char*>(meta.data), meta.nbytes});
        check(format.group_size() == 256, "modulation requires H256 ConvRot");
        const auto scale = tensor(source, key+"weight_scale", "F32", {mod_width,1});
        for (float v : view<float>(scale)) check(v > 0 && std::isfinite(v), "invalid modulation scale");
        stage(tensor(source, key+"weight", "I8", {mod_width,bottleneck}), codes);
        stage(scale, scales);
        stage(tensor(source, key+"bias", "BF16", {mod_width}), bias);
        l0_.launch(convert, bottleneck/256,mod_width,1, 16,1,1, codes, scales, matrix, bottleneck);
        // Strided output order [step, block, scale_attn/gate_attn/scale_ffn/gate_ffn, channel].
        l0_.launch(project, mod_width/64,(steps+15)/16,1, 64,1,1,
                   gpu.h, matrix, bias, result.mods + i*mod_width, steps, mod_width, bottleneck, stride,
                   gpu.prepared_mods ? 3 : 0);
    }
    l0_.sync();
    if (refs) {
        auto error = [&](void* device, std::span<const uint16_t> expected) {
            std::vector<uint16_t> actual(expected.size());
            L0Runtime::DmaUnwindGuard read_guard(l0_);
            l0_.d2h(actual.data(), device, expected.size_bytes());
            l0_.sync();
            return compare(actual, expected).relative_l2;
        };
        result.mod_error = error(result.mods, view<uint16_t>(tensor(*refs, "modulation", "BF16",
                                                                    {steps,layers,4,hidden})));
        result.final_error = error(result.last, view<uint16_t>(tensor(*refs, "final_modulation", "BF16",
                                                                      {steps,hidden})));
        result.caption_error = error(result.caption, view<uint16_t>(
            tensor(f->store, "block0_input", "BF16", {gpu.rows,hidden})).first(caption_size));
    }
    return commit();
}

} // namespace xe2::imagegen
