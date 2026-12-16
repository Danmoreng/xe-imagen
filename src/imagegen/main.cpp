// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for the standalone XE Imagen CLI.
#include "block.hpp"
#include "device.hpp"
#include "plan.hpp"
#include "request.hpp"
#include "magic.hpp"
#include "embedding.hpp"
#include "server.hpp"
#include <charconv>
#include <chrono>
#include <iostream>
#include <iomanip>

namespace xe2::imagegen {

// The immediate and recorded lists both execute in order. All inputs,
// including the original residual, survive a replay without another upload.
static int run_block(BlockFixture& f, const std::string& dir, int repeats, bool replay) {
    const int n = f.rows, d = hidden;
    Device device(n, dir);
    auto& l0_ = device.l0_;
    Weights dev;
    const auto start = Clock::now();
    for (auto& [name, t] : f.store.tensors()) {
        if (name == "positions" || name == "block0_output") continue;
        if (device.packed && name.ends_with(".weight") && t.shape.size() == 2) {
            const int rows = int(t.shape[0]), k = int(t.shape[1]);
            const auto* src = reinterpret_cast<const uint16_t*>(t.data);
            std::vector<uint16_t> panel(t.nbytes / 2);
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < k; ++c) panel[packed_offset(r,c,k)] = src[size_t(r)*k+c];
            L0Runtime::DmaUnwindGuard guard(l0_);
            dev[name] = l0_.alloc_device(t.nbytes);
            l0_.h2d(dev[name], panel.data(), t.nbytes);
            l0_.sync();
            device.transferred += t.nbytes;
        } else dev[name] = device.upload(f.store, t);
    }
    // Build the SiLU table before recording. Otherwise every graph
    // replay would repeat this one-time setup inside the timed block.
    if (device.packed_swiglu) device.silu_table();
    l0_.sync();
    const double staging = elapsed_ms(start);
    auto dispatch = [&] {
        device.block(dev, dev.at("block0_input"), dev.at("block0_mod"), dev.at("rope"));
    };
    ze_command_list_handle_t graph = nullptr;
    if (replay) {
        graph = l0_.begin_record();
        try { dispatch(); l0_.end_record(graph); }
        catch (...) { l0_.abort_record(); throw; }
    }
    auto execute = [&] {
        if (graph) { l0_.submit_recorded(graph); l0_.sync_queue(); }
        else { dispatch(); l0_.sync(); }
    };
    execute();
    if (l0_.ts_enabled_) {
        if (replay) throw std::invalid_argument("timestamp profiling requires immediate mode");
        l0_.ts_begin();
        auto t = Clock::now();
        execute();
        l0_.ts_dump("ideogram46", elapsed_ms(t));
    }
    std::vector<double> times;
    for (int i = 0; i < repeats; ++i) {
        const auto t = Clock::now();
        execute();
        times.push_back(elapsed_ms(t));
    }
    std::vector<uint16_t> result(n*d);
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.d2h(result.data(), device.h, result.size()*2);
    l0_.sync();
    const auto& expected = f.store.get("block0_output");
    const auto metrics = compare(result, {reinterpret_cast<const uint16_t*>(expected.data), result.size()});
    std::cout << std::boolalpha << std::setprecision(10)
              << "{\"device\":" << json_escape(l0_.device_name_) << ",\"arch\":" << json_escape(l0_.arch_tag_)
              << ",\"rows\":" << n << ",\"synthetic\":" << f.synthetic << ",\"replay\":" << replay
              << ",\"device_allocated_bytes\":" << l0_.alloc_device_bytes_.load()
              << ",\"upload_bytes\":" << device.transferred << ",\"stage_ms\":" << staging
              << ",\"relative_l2\":" << metrics.relative_l2 << ",\"cosine\":" << metrics.cosine
              << ",\"max_abs\":" << metrics.max_abs << ",\"different\":" << metrics.different
              << ",\"pass\":" << metrics.passes() << ",\"samples_ms\":[";
    for (size_t i = 0; i < times.size(); ++i) std::cout << (i ? "," : "") << times[i];
    std::sort(times.begin(), times.end());
    std::cout << "],\"median_ms\":" << (times[repeats/2] + times[(repeats-1)/2])/2 << "}\n";
    return metrics.passes() ? 0 : 3;
}

} // namespace xe2::imagegen

int main(int argc, char** argv) try {
    using namespace xe2::imagegen;
    const std::string cmd = argc > 1 ? argv[1] : "";
    if (cmd == "devices" && argc == 2) {
        xe2::L0Runtime::list_devices();
        return 0;
    }
    if (cmd == "--version" && argc == 2) {
        std::cout << "XE Imagen " << XE_IMAGEN_VERSION << "\n";
        return 0;
    }
    if (cmd == "gallery-worker" && argc == 4) return gallery_worker(argv[2], argv[3]);
    if (cmd == "options" && argc == 2) {
        std::cout << "Image models";
        for (const auto& model : models)
            std::cout << ' ' << model.id << (model.family == default_model.family ? " (default)" : "");
        std::cout << "\nSamplers";
        for (auto name : sampler_names) std::cout << ' ' << name;
        std::cout << "\nSchedulers";
        for (auto name : scheduler_names) std::cout << ' ' << name;
        std::cout << "\nText encoder modes tiled reference xmx\nGeneration modes quality (default) speed\n";
        return 0;
    }
    if (cmd == "structured" && argc == 3) {
        std::cout << structured_prompt(JsonParser::parse_document(read_input(argv[2]),true));
        return 0;
    }
    constexpr auto serve_usage = "xe-imagen serve --manifest FILE [--output DIR] [--port 8147] [--gallery-models DIR] [--gallery-device cpu|gpu|b70] [--magic-lora FILE] [--magic-dflash FILE] [--verified-cache DIR] [--preload none|speed|quality] [--session-idle SECONDS|forever] [--isolate] [--guard FILE] [--session-check FILE] [--kernels DIR]\n";
    if (cmd == "serve" && argc == 3 && std::string_view(argv[2]) == "--help") {
        std::cout << serve_usage;
        return 0;
    }
    if (cmd == "serve" || cmd == "studio-worker") return serve(argc-2,argv+2,cmd=="studio-worker");
    if (cmd == "prepare" && argc == 4) return prepare_assets(argv[2],argv[3]);
    if (cmd == "magic" && argc >= 8)
        return magic(argv[2],argv[3],argv[4],argv[5],argc-6,argv+6);
    if (cmd == "snapback" && argc >= 5)
        return postprocess(argv[2],argv[3],argv[4],argc-5,argv+5);
    if (cmd == "bench-sampling" && argc >= 7) {
        size_t count = 0;
        const auto end = argv[4] + std::strlen(argv[4]);
        auto [p, ec] = std::from_chars(argv[4],end,count);
        if (p != end || ec != std::errc{} || count == 0)
            throw std::invalid_argument("expected a positive sampling count");
        std::string digest;
        auto jobs = read_requests(argc-5,argv+5,digest);
        return generate(argv[2],argv[3],{},std::move(jobs),digest,false,{},false,nullptr,false,count);
    }
    if ((cmd == "generate" && argc >= 7) || (cmd == "inspect" && argc >= 5)) {
        const bool preview = cmd == "inspect";
        const int offset = preview ? 3 : 5;
        std::string jobs_hash;
        auto jobs = read_requests(argc-offset,argv+offset,jobs_hash);
        return generate(argv[2], preview?"":argv[3], preview?"":argv[4], std::move(jobs),jobs_hash,preview);
    }
    if (cmd == "verify" && argc >= 3 && argc <= 5) {
        JsonVal doc;
        (void)plan(argv[2], &doc);
        if (argc>=4) {
            const auto& files = doc.at("components").at("encoder").arr();
            if (files.size()!=1) throw std::invalid_argument("expected one Magic Prompt encoder");
            const auto path = std::filesystem::canonical(argv[2]).parent_path()/files[0].at("path").as_str();
            verify_magic_weights(path,argv[3],argc==5 ? argv[4] : "");
        }
        std::cout << "Model verification complete\n";
        return 0;
    }
    if (cmd == "plan" && argc == 3) {
        auto result = plan(argv[2]);
        std::cout << json_stringify(result) << '\n';
        return result.at("fits").as_bool() ? 0 : 2;
    }
    if (cmd == "render" && argc == 6)
        return render(argv[2], argv[3], argv[4], argv[5], {}, false);
    if (cmd == "bench" && argc == 6)
        return render(argv[2], argv[3], argv[4], argv[5], {}, true);
    if (cmd == "validate" && argc == 7)
        return render(argv[2], argv[3], argv[4], argv[5], argv[6], false);
    if (cmd == "denoise" && argc == 6)
        return denoise(argv[2], argv[3], argv[4], argv[5]);
    if (cmd == "block" && (argc == 5 || (argc == 6 && std::string(argv[5]) == "--replay"))) {
        int count = 0;
        const auto end = argv[4] + std::strlen(argv[4]);
        auto [p, ec] = std::from_chars(argv[4], end, count);
        if (p != end || ec != std::errc{} || count < 1 || count > 100)
            throw std::invalid_argument("expected 1..100 repeats");
        BlockFixture fixture(argv[2]);
        return run_block(fixture, argv[3], count, argc == 6);
    }
    std::cerr << "usage: xe-imagen devices\n       xe-imagen generate MANIFEST KERNEL_DIR NEW_DIR [--png-compression 0..9] [--no-mod-cache] [--no-block-skip] [--no-ref-cache] [--no-tile-skip] [--anima-int8 original|trial|off] --prompt TEXT [--model MODEL] [--mode quality|speed] [--seed N] [--width W --height H]\n"
                 "       xe-imagen generate MANIFEST KERNEL_DIR NEW_DIR [--png-compression 0..9] [--no-mod-cache] [--no-block-skip] [--no-ref-cache] [--no-tile-skip] [--anima-int8 original|trial|off] --jobs FILE.json [--mode quality|speed] [--allow-external-paths]\n"
                 "       xe-imagen bench-sampling MANIFEST KERNEL_DIR COUNT --prompt TEXT [--steps N] [--mode speed|quality]\n"
                 "       xe-imagen inspect MANIFEST --prompt-file TEXT_FILE [--sampler NAME --scheduler NAME --steps N]\n"
                 "       xe-imagen magic MANIFEST KERNEL_DIR LORA_OR_DASH NEW_DIR --prompt TEXT [--model MODEL] [--image FILE] [--mode quality|speed|reference] [--text-precision auto|bf16|w8a16|w8a8|legacy] [--temperature 0 --draft auto|off|lookup|dflash|hybrid [--dflash FILE] [--draft-tokens 1..7]]\n"
                 "       xe-imagen snapback EDIT.png REFERENCE.png NEW.png [--mask FILE --mask-channel red]\n"
                 "       xe-imagen structured SPEC.json | options\n"
                 << "       " << serve_usage <<
                 "       xe-imagen prepare MANIFEST.json COMFY_DIR\n"
                 "       xe-imagen verify MANIFEST.json [LORA [DRAFT]]\n"
                 "       xe-imagen plan MANIFEST.json\n"
                 "       xe-imagen render|bench MANIFEST.json INPUTS_DIR KERNEL_DIR NEW_DIR\n"
                 "       xe-imagen validate MANIFEST.json INPUTS_DIR KERNEL_DIR NEW_DIR CAPTURE_DIR\n"
                 "       xe-imagen denoise MANIFEST.json CAPTURE_DIR KERNEL_DIR NEW_DIR\n"
                 "       xe-imagen block BLOCK.safetensors KERNEL_DIR REPEATS [--replay]\n"
                 "Use @embedded for KERNEL_DIR to run the bundled kernels.\n";
    return 1;
} catch (const std::exception& e) {
    std::cerr << "xe-imagen: " << e.what() << '\n';
    return 1;
}
