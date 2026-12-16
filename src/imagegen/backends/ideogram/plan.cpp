// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for the standalone XE Imagen runtime.
#include "imagegen/planning.hpp"
#include <set>

namespace xe2::imagegen {
using namespace planning;

namespace {
void check(const Inventory& inv, const std::string& name, std::vector<Bytes> dims, const std::string& dtype = "") {
    auto it = inv.find(name);
    require(it != inv.end() && it->second.shape == dims && (dtype.empty() || it->second.dtype == dtype),
            "missing or incompatible tensor " + name);
}

void check_quantized(const Inventory& inv, const std::string& name, const TensorSpec& spec) {
    require(name.ends_with(".weight") && spec.shape.size() == 2, "invalid INT8 matrix " + name);
    check(inv, name + "_scale", {spec.shape[0], 1}, "F32");
    const auto meta = inv.find(name.substr(0, name.size() - 6) + "comfy_quant");
    require(meta != inv.end() && meta->second.dtype == "U8", "missing quantization metadata " + name);
    const auto group = meta->second.rotation_group;
    require((group == 64 || group == 256) && spec.shape[1] % group == 0, "invalid ConvRot group " + name);
}

void validate_markers(const Components& w) {
    const bool quant = w.precision == "int8_convrot";
    require(quant || w.precision == "bf16", "unsupported precision");
    const std::string core = quant ? "I8" : "BF16";
    // Comfy exports may wrap the language model with a common prefix.
    std::string prefix;
    bool found = false;
    const std::string suffix = "layers.0.self_attn.q_proj.weight";
    for (const auto& [name, _] : w.encoder) {
        if (!name.ends_with(suffix)) continue;
        require(!found, "ambiguous encoder");
        prefix = name.substr(0, name.size() - suffix.size());
        found = true;
    }
    require(found, "missing Qwen3-VL encoder");
    check(w.encoder, prefix + "embed_tokens.weight", {151936,4096}, core);
    for (int i = 0; i < 36; ++i) {
        const auto p = prefix + "layers." + std::to_string(i) + ".";
        for (auto norm : {"self_attn.q_norm", "self_attn.k_norm"})
            check(w.encoder, p + norm + ".weight", {128});
        for (auto norm : {"input_layernorm", "post_attention_layernorm"})
            check(w.encoder, p + norm + ".weight", {4096});
        for (auto proj : {"q_proj", "o_proj"})
            check(w.encoder, p + "self_attn." + proj + ".weight", {4096,4096}, core);
        for (auto proj : {"k_proj", "v_proj"})
            check(w.encoder, p + "self_attn." + proj + ".weight", {1024,4096}, core);
        for (auto proj : {"gate_proj", "up_proj"})
            check(w.encoder, p + "mlp." + proj + ".weight", {12288,4096}, core);
        check(w.encoder, p + "mlp.down_proj.weight", {4096,12288}, core);
    }
    check(w.vae, "decoder.conv_in.weight", {512,32,3,3});
    check(w.vae, "decoder.conv_out.weight", {3,128,3,3});
    check(w.vae, "bn.running_mean", {128});
    check(w.vae, "bn.running_var", {128});

    // ComfyUI 35415ae, Ideogram4Transformer with reference support.
    const auto linear = [&](const std::string& name, Bytes out, Bytes in) {
        check(w.dit, name + ".weight", {out, in});
        check(w.dit, name + ".bias", {out});
    };
    linear("ref_latent_proj", 4608, 512);
    linear("llm_cond_proj", 4608, 53248);
    linear("input_proj", 4608, 128);
    linear("t_embedding.mlp_in", 4608, 4608);
    linear("t_embedding.mlp_out", 4608, 4608);
    linear("adaln_proj", 512, 4608);
    linear("final_layer.linear", 128, 4608);
    linear("final_layer.adaln_modulation", 4608, 512);
    check(w.dit, "llm_cond_norm.weight", {53248});
    check(w.dit, "reference_latent_indicator.weight", {2,4608});
    check(w.dit, "embed_image_indicator.weight", {2,4608});
    for (int i = 0; i < 34; ++i) {
        const auto p = "layers." + std::to_string(i) + ".";
        check(w.dit, p + "attention.qkv.weight", {13824,4608}, core);
        check(w.dit, p + "attention.o.weight", {4608,4608}, core);
        check(w.dit, p + "attention.norm_q.weight", {256});
        check(w.dit, p + "attention.norm_k.weight", {256});
        check(w.dit, p + "feed_forward.w1.weight", {12288,4608}, core);
        check(w.dit, p + "feed_forward.w2.weight", {4608,12288}, core);
        check(w.dit, p + "feed_forward.w3.weight", {12288,4608}, core);
        check(w.dit, p + "adaln_modulation.weight", {18432,512}, core);
        check(w.dit, p + "adaln_modulation.bias", {18432});
        if (quant) check(w.dit, p + "attention.comfy_attention.config", {37}, "U8");
        for (auto norm : {"attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"})
            check(w.dit, p + norm + ".weight", {4608});
    }
    require(w.dit.size() == 19u + 34u * (quant ? 26u : 13u), "unexpected DiT tensors");
}

JsonVal account(const Job& job, const Components& weights, bool expand) {
    JsonVal components = jv_obj();
    std::multiset<Bytes> evictable;
    Bytes largest = 0;
    auto inventory = [&](const std::string& role, const Inventory& tensors) {
        Bytes raw = 0, allocated = 0, matrices = 0;
        for (const auto& [name, spec] : tensors) {
            require(spec.dtype != "I64" || role == "vae", "I64 only permitted for VAE batch statistics");
            if (spec.dtype == "I8" || spec.dtype == "U8")
                require(weights.precision == "int8_convrot" && role != "vae", "unexpected low-precision tensor " + name);
            if (spec.dtype == "I8") {
                check_quantized(tensors, name, spec);
                ++matrices;
            }
            const auto bytes = tensor_size(name, spec);
            raw += bytes;
            require(raw <= max_bytes, "component too large");
            // CPU-dequantized weights replace the matrix, scales and config.
            // No second packed copy is charged on the device.
            if (expand && (spec.dtype == "U8" || name.ends_with(".weight_scale"))) continue;
            const auto padded = align(expand && spec.dtype == "I8" ? 2 * bytes : bytes);
            allocated += padded;
            require(allocated <= max_bytes, "component too large");
            largest = std::max(largest, padded);
            if (role == "dit") evictable.insert(padded);
        }
        auto item = jv_obj();
        item.obj() = {{"tensor_count", jv_int(tensors.size())}, {"payload_bytes", jv_int(raw)},
                    {"allocation_bytes", jv_int(allocated)}, {"convrot_matrices", jv_int(matrices)}};
        components.obj()[role] = std::move(item);
        return allocated;
    };
    const auto encoder = inventory("encoder", weights.encoder);
    const auto dit = inventory("dit", weights.dit);
    const auto vae = inventory("vae", weights.vae);

    // Independent lifetimes. Conservative full component residency per phase.
    // Reserve covers driver overhead, encoder workspace, small scratch and metadata.
    const Bytes images = job.shape.image_rows();
    const Bytes rows = job.text + images;
    const Bytes pixels = images * 256;
    const Bytes taps = align(job.text * 53248 * 4);
    const Bytes prompt = align(job.text * 4608 * 2);
    const Bytes latent = align(job.shape.latent_elements() * 4);
    const Bytes hidden = align(rows * 4608 * 2);
    const Bytes qkv = align(rows * 3 * 4608 * 2);
    const Bytes frame = align(Bytes(job.tiles.capacity) * 256 * 2);
    const Bytes encode = job.reserve + encoder + taps;
    const Bytes prepare = job.reserve + dit + taps + prompt + latent;

    // The block replay keeps its input, normalized rows and output separate.
    // Reuse QKV for the 512-row FFN gate, up and down tiles.
    const Bytes tiles = 512 * (4608 + 2 * 12288) * 2;
    const Bytes arena = 3 * hidden + std::max(qkv, tiles);
    const Bytes scratch = arena + silu_table_bytes + 2 * latent + align(rows * 2048);
    const Bytes denoise = job.reserve + dit + prompt + scratch;
    const Bytes decode = job.reserve + silu_table_bytes + vae + prompt + latent + 3 * frame;
    largest = std::max({largest, taps, qkv, tiles, frame});

    // Keep prompt rows for another seed. Evict whole aligned weight allocations
    // only after step 12, preferring the smallest tensor that covers the deficit.
    Bytes retained = dit;
    while (retained && decode + retained > job.device) {
        auto it = evictable.lower_bound(decode + retained - job.device);
        if (it == evictable.end()) --it;
        retained -= *it;
        evictable.erase(it);
    }
    const Bytes peak = std::max({encode, prepare, denoise, decode + retained});
    std::string reason;
    if (largest > job.max_alloc) reason = "single_allocation";
    else if (encode > job.device) reason = "encode";
    else if (prepare > job.device) reason = "prepare";
    else if (denoise > job.device) reason = "denoise";
    else if (decode > job.device) reason = "decode";

    auto phases = jv_obj();
    phases.obj() = {{"encode", jv_int(encode)}, {"prepare", jv_int(prepare)},
                  {"denoise", jv_int(denoise)}, {"decode", jv_int(decode + retained)}};
    auto report = jv_obj();
    report.obj() = {{"storage", jv_str(expand ? "bf16_expanded" : "as_stored")}, {"components", std::move(components)},
                  {"image_rows", jv_int(images)}, {"packed_rows", jv_int(rows)},
                  {"tap_bytes", jv_int(taps)}, {"conditioning_bytes", jv_int(prompt)},
                  {"vae_tiles", jv_int(job.tiles.count())}, {"vae_frame_bytes", jv_int(frame)},
                  {"latent_bytes", jv_int(latent)}, {"denoise_scratch_bytes", jv_int(scratch)},
                  {"phase_bytes", std::move(phases)}, {"peak_device_bytes", jv_int(peak)},
                  {"largest_allocation_bytes", jv_int(largest)},
                  {"host_staging_bytes", jv_int(std::max(2 * (16 * MiB + 4096), pixels * 3))},
                  {"retained_dit_bytes", jv_int(retained)}, {"evicted_dit_bytes", jv_int(dit - retained)},
                  {"fits", jv_bool(reason.empty())}, {"limiting_phase", jv_str(reason)}};
    return report;
}

} // namespace

JsonVal estimate(const JsonVal& request, const JsonVal& profile, const Components& weights) {
    const auto job = parse_job(request, profile);
    validate_markers(weights);
    auto report = account(job, weights, false);
    if (weights.precision == "int8_convrot") report.obj()["bf16_expanded"] = account(job, weights, true);
    report.obj()["kind"] = jv_str("ideogram-4.6-dev-memory-estimate");
    report.obj()["precision"] = jv_str(weights.precision);
    report.obj()["request"] = request;
    report.obj()["profile"] = profile;
    return report;
}

void Ideogram::validate_manifest(const JsonVal& doc) {
    (void)parse_job(doc.at("request"),doc.at("profile"));
    const auto& precision = doc.at("precision").as_str();
    require(precision == "bf16" || precision == "int8_convrot", "unsupported precision");
    if (precision == "bf16") return;
    const auto& files = doc.at("components");
    // ideogram-ai/Ideogram-4.6-dev-Comfy at d93b2476272e07ca999f8931ed950b7d8691c2ac.
    pin(files, "encoder", 9350798360, "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f");
    pin(files, "dit", 9588217306, "065b12b2ccd96cf7a79a89d8bb8bd932e7fd756b24ed249c980d1a712042d5af");
    pin_flux2_vae(files);
}

JsonVal Ideogram::memory_plan(const JsonVal& doc, const Components& weights) {
    return estimate(doc.at("request"), doc.at("profile"), weights);
}
} // namespace xe2::imagegen
