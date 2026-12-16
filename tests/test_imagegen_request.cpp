// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "imagegen/request.hpp"
#include "imagegen/file_io.hpp"
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {
using namespace xe2::imagegen;
void require(bool ok) {
    if (!ok) throw std::runtime_error("request parsing regression");
}
Request parse(const std::string& object) {
    return parse_request(JsonParser::parse_document(object,true),"jobs");
}
void reject(const std::string& object) {
    try { (void)parse(object); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid job accepted: "+object);
}
} // namespace

int main() try {
    {
        namespace fs = std::filesystem;
        char pattern[] = "/tmp/xe-confined-XXXXXX";
        const auto* path = ::mkdtemp(pattern);
        require(path != nullptr);
        const auto png = fs::path(path) / "alpha.png";
        const auto upload = fs::path(path) / "alpha.pixels";
        save_png(png, Image{1,2,{1,0,0,0,1,0},{0,1}});
        auto bytes = read_regular_file_bounded(png,4096);
        spool_upload(upload,bytes);
        const auto original = read_input_image(png,false);
        const auto header = read_input_image(upload,true,true);
        const auto decoded = read_input_image(upload,true);
        require(original.digest == decoded.digest && header.digest == decoded.digest);
        require(header.image.width == 2 && header.image.height == 1 && header.image.rgb.empty());
        require(original.image.rgb == decoded.image.rgb && original.image.alpha == decoded.image.alpha);
        fs::resize_file(upload,fs::file_size(upload)-1);
        try { (void)read_input_image(upload,true); require(false); }
        catch (const std::runtime_error& e) { require(std::string_view(e.what()).find("size") != std::string_view::npos); }
        auto link = fs::path(path) / "dangling";
        fs::create_symlink("../missing-" + link.parent_path().filename().string(), link);
        bool rejected = false;
        try { (void)confined_path(path, "dangling"); }
        catch (const std::invalid_argument&) { rejected = true; }
        fs::remove_all(path);
        require(rejected);
    }
    auto single = parse(R"({"prompt":"雨","seed":"18446744073709551615"})");
    require(single.encoder_mode == "tiled" && single.mode.empty());
    require(single.reuse_steps.empty());
    require(single.model=="ideogram");
    const auto speed = parse(R"({"prompt":"light","mode":"speed"})");
    require(speed.schedule.sigmas == single.schedule.sigmas && speed.schedule.eval_sigmas.size() == 12);
    for (size_t step = 0; step < speed.schedule.eval_sigmas.size(); ++step)
        require(Ideogram::staged_qk(speed, speed.schedule.eval_sigmas[step]) == (step >= 4));
    require(!Ideogram::staged_qk(single, 0.5f));
    for (auto extra : {R"("reference":["x"])", R"("init":"x")", R"("cfg":2)", R"("denoise":0.5)",
                       R"("steps":8)", R"("sampler":"heun")", R"("scheduler":"simple")", R"("cache_threshold":0.081)"})
        require(!Ideogram::staged_qk(parse(std::string(R"({"prompt":"test","mode":"speed",)") + extra + "}"), 0.5f));
    const auto anima=parse(R"({"prompt":"light","model":"anima"})");
    require(anima.sampling.steps==10 && anima.sampling.scheduler=="simple" && anima.sampling.sampler=="euler");
    require(anima.schedule.sigmas.size()==11 && anima.schedule.sigmas[0]==1 &&
            anima.schedule.sigmas[5]==0.75f && anima.schedule.sigmas[9]==0.25f && anima.schedule.sigmas.back()==0);
    require(parse(R"({"prompt":"x","model":"anima","steps":8,"width":1536,"height":1024})").schedule.eval_sigmas.size()==8);
    require(parse(R"({"prompt":"x","model":"anima","scheduler":"custom","sigmas":[1,0.3,0]})").schedule.sigmas.size()==3);
    reject(R"({"model":"anima","structured":{"high_level_description":"clouds","elements":[]}})");
    for (auto extra : {R"("reference":["x"])", R"("init":"x")", R"("cfg":2)", R"("denoise":0.5)",
                       R"("width":1936)", R"("height":301)", R"("sampler":"heun")", R"("scheduler":"ideogram4")",
                       R"("cache_threshold":0.081)", R"("negative":"test")"})
        reject(std::string(R"({"prompt":"x","model":"anima",)") + extra + "}");
    const auto flux=parse(R"({"prompt":"light","model":"flux3"})");
    require(flux.sampling.steps==16 && flux.sampling.scheduler=="simple" && flux.schedule.sigmas.size()==17);
    require(flux.schedule.sigmas[0]==1 && flux.schedule.sigmas[8]==0.873896598815918f &&
            flux.schedule.sigmas[15]==0.31600552797317505f && flux.schedule.sigmas.back()==0);
    require(parse(R"({"prompt":"x","model":"flux3","steps":15,"sampler":"er_sde"})").schedule.eval_sigmas.size()==15);
    require(parse(R"({"prompt":"x","model":"flux3","scheduler":"custom","sigmas":[1,0.3,0]})").schedule.sigmas.size()==3);
    reject(R"({"prompt":"x","model":"unknown"})");
    const auto full = parse(R"({"model":"flux3","prompt":"edit","width":4096,"height":4096,"reference":["a","b","c","d","e","f","g","h","i","j"]})");
    require(full.reference.size()==10 && full.sampling.width==4096 && full.sampling.height==4096);
    auto tail = parse(R"({"model":"flux3","prompt":"edit","init":"a","steps":8,"denoise":0.5})");
    require(tail.schedule.sigmas.size()==9 && tail.schedule.sigmas.front()==flux.schedule.sigmas[8]);
    const auto flux_layout = parse(R"({"model":"flux3","structured":{"high_level_description":"Poster ",
        "elements":[{"bbox":[2,1,700,400],"type":"text","text":"星","desc":"Title"}]}})");
    require(flux_layout.prompt==R"(Poster [{"id": "obj_1", "bbox": [2, 1, 700, 400], "desc": "Title \"星\""}])");
    const auto edit = parse(R"({"model":"flux3","reference":["x","y"],"structured":{"high_level_description":"Edit",
        "elements":[{"bbox":[2,1,700,400],"crop":[1,2,300,400],"desc":"move","reference_index":1},
                    {"bbox":[0,0,500,500],"crop":[0,0,500,500],"remove":true,"desc":"remove"},
                    {"bbox":[0,0,500,500],"desc":"add"}]}})");
    require(edit.prompt.find(R"("from": "ref_image_1", "src_bbox": [1, 2, 300, 400], "tgt_bbox": [2, 1, 700, 400])")!=std::string::npos);
    require(edit.prompt.find(R"("tgt_bbox": null)")!=std::string::npos);
    require(edit.prompt.find(R"("from": null, "src_bbox": null)")!=std::string::npos);
    reject(R"({"model":"flux3","reference":"x","structured":{"elements":[{"bbox":[0,0,10,10],"crop":[0,0,1,1],"reference_index":1}]}})");
    reject(R"({"model":"flux3","structured":{"elements":[{"bbox":[0,0,10,10],"remove":true}]}})");
    reject(R"({"model":"flux3","prompt":"edit","denoise":0.5})");
    for (auto extra : {R"("cfg":2)", R"("sampler":"heun")", R"("scheduler":"ideogram4")", R"("steps":201)",
                       R"("reference":["1","2","3","4","5","6","7","8","9","10","11"])", R"("width":4112)", R"("cache_threshold":0.081)"})
        reject(std::string(R"({"prompt":"x","model":"flux3",)") + extra + "}");
    require(!Flux3::uses_reference_cache(flux));
    const auto cached = parse(R"({"model":"flux3","prompt":"edit","mode":"speed","reference":"x"})");
    require(Flux3::uses_reference_cache(cached) && cached.schedule.sigmas == flux.schedule.sigmas);
    reject(R"({"model":"flux3","prompt":"edit","reference":"x","mode":"speed","reference_cache":true})");
    reject(R"({"model":"flux3","prompt":"edit","reference":"x","mode":"speed","reference_cache":false})");
    require(!Flux3::uses_reference_cache(parse(R"({"model":"flux3","prompt":"edit","mode":"quality","reference":"x"})")));
    require(!Flux3::uses_reference_cache(parse(R"({"model":"flux3","prompt":"edit","mode":"speed"})")));
    for (auto extra : {R"("sampler":"er_sde")", R"("steps":7)", R"("init":"a")",
                       R"("scheduler":"custom","sigmas":[1,0.3,0])"})
        require(!Flux3::uses_reference_cache(parse(std::string(R"({"model":"flux3","prompt":"edit","reference":"x","mode":"speed",)") + extra + "}")));
    require(single.cache_threshold == 0);
    auto adaptive = parse(R"({"prompt":"test","cache_threshold":0.1,"mode":"speed"})");
    require(adaptive.cache_threshold == 0.1 && adaptive.reuse_steps.empty());
    require(adaptive.schedule.sigmas == single.schedule.sigmas);
    for (auto value : {"true", "-0.1", "1.1", "null"})
        reject(std::string(R"({"prompt":"test","cache_threshold":)") + value + "}");
    reject(R"({"prompt":"test","cache_threshold":0.1,"reuse_steps":[7]})");
    reject(R"({"prompt":"test","cache_threshold":0.1,"init":"a.png"})");
    reject(R"({"prompt":"test","cache_threshold":0.1,"mode":"quality"})");
    require(parse(R"({"prompt":"test","reuse_steps":[4,6]})").reuse_steps == std::vector<int>({4,6}));
    for (auto list : {"1", "[1]", "[4,5]", "[6,4]", "[2,2]", "[12]", "[3.1]"})
        reject(std::string(R"({"prompt":"test","reuse_steps":)") + list + "}");
    for (auto extra : {R"("sampler":"heun")", R"("scheduler":"normal")", R"("cfg":2)",
                       R"("mode":"quality")", R"("init":"a.png")", R"("reference":"a.png")", R"("denoise":0.4)"})
        reject(std::string(R"({"prompt":"test","reuse_steps":[3],)") + extra + "}");
    require(parse(R"({"prompt":"x","mode":"speed"})").mode == "speed");
    require(parse(R"({"prompt":"test","width":4096,"height":4096})").sampling.width == 4096);
    reject(R"({"prompt":"test","width":4112,"height":4096})");
    require(parse(R"({"prompt":"x","mode":"quality"})").mode == "quality");
    reject(R"({"prompt":"x","mode":"fast"})");
    reject(R"({"prompt":"x","mode":null})");
    reject(R"({"prompt":"x","mode":""})");
    {
        char mode[] = "--mode", speed[] = "speed", prompt[] = "--prompt";
        char* args[] = {mode, speed, prompt, mode};
        std::string hash;
        auto rows = read_requests(4,args,hash);
        require(rows.size()==1 && rows[0].mode=="speed" && rows[0].prompt=="--mode");
        char off[] = "--no-mod-cache", level[] = "--png-compression", four[] = "4";
        char model[] = "--model", anima[] = "anima", invalid[] = "10";
        char* controls[] = {level, four, off, model, anima, prompt, off};
        rows = read_requests(7, controls, hash);
        require(rows[0].png_compression == 4 && !rows[0].mod_cache && rows[0].prompt == off);
        controls[1] = invalid;
        auto fails = [&](int n, char** argv) {
            try { read_requests(n, argv, hash); } catch (const std::exception&) { return true; }
            return false;
        };
        require(fails(7, controls));
        char* wrong[] = {off, prompt, off};
        require(fails(3, wrong));
        char no_blocks[] = "--no-block-skip", no_refs[] = "--no-ref-cache", no_tiles[] = "--no-tile-skip";
        char option[] = "--anima-int8", trial[] = "trial", flux[] = "flux3";
        char* edit[] = {no_refs, no_tiles, no_blocks, model, flux, mode, speed, prompt, no_tiles};
        rows = read_requests(9, edit, hash);
        require(!rows[0].ref_cache && !rows[0].tile_skip && !rows[0].block_skip && rows[0].prompt == no_tiles);
        edit[0] = no_tiles;
        require(fails(9, edit));
        edit[0] = no_refs;
        edit[4] = anima;
        require(fails(9, edit));
        char* candidate[] = {option, trial, no_blocks, model, anima, mode, speed, prompt, trial};
        rows = read_requests(9, candidate, hash);
        require(rows[0].anima_int8 == Request::AnimaInt8::trial && !rows[0].block_skip && rows[0].prompt == trial);
        candidate[4] = flux;
        require(fails(9, candidate));
        char* implicit[] = {option, trial, model, anima, prompt, trial};
        require(fails(6, implicit));
    }
    require(parse(R"({"prompt":"x","encoder_mode":"xmx"})").encoder_mode == "xmx");
    require(parse(R"({"prompt":"x","encoder_mode":"reference"})").encoder_mode == "reference");
    reject(R"({"prompt":"x","encoder_mode":"unknown"})");
    require(single.seed == std::numeric_limits<uint64_t>::max() && single.prompt=="雨" &&
            single.schedule.sigmas.size() == 13 && !single.needs_negative());
    const auto batch = parse_jobs(R"([
        {"prompt":"The year 18446744073709551616","seed":9223372036854775807},
        {"prompt":"cover","seed":9223372036854775809,"magic_seed":18446744073709551615,"magic_lora":"a"},
        {"prompt":"tea","seed":18446744073709551615}
    ])","jobs");
    require(batch.size()==3 && batch[0].seed==9223372036854775807ULL &&
            batch[1].seed==9223372036854775809ULL && batch[1].magic.seed==18446744073709551615ULL &&
            batch[2].seed==single.seed);
    for (const auto* bad : {R"([{"prompt":"x","mode":"quality"},{"prompt":"y","mode":"speed"}])",
                            R"([{"prompt":"x","mode":"speed"},{"prompt":"y"}])",
                            R"([{"prompt":"x","seed":18446744073709551616}])",
                            R"([{"prompt":"x","seed":9223372036854775808,"seed":7}])",
                            R"([{"prompt":"x","seed":9.223372036854776e18}])"}) {
        bool rejected = false;
        try { (void)parse_jobs(bad,"jobs"); }
        catch (const std::exception&) { rejected = true; }
        require(rejected);
    }
    for (auto data : {R"([{"prompt":"x","reference":["../outside.png"]}])",
                      R"([{"prompt":"x","init":"/tmp/input.png"}])",
                      R"([{"prompt":"x","magic_lora":"../model"}])"}) {
        try { (void)parse_jobs(data,"jobs"); require(false); }
        catch (const std::invalid_argument&) {}
    }
    require(parse_jobs(R"([{"prompt":"x","init":"/tmp/input.png"}])","jobs",true).front().init == "/tmp/input.png");
    auto dual = parse(R"({"prompt":"edit","reference":["x.png","y.png"],"mask":"z.png","mask_channel":"green",
                            "snapback":true,"shade_match":false,"cfg":2.5,"negative":"blue"})");
    require(dual.reference.size()==2 && dual.reference[1]=="jobs/y.png" && dual.mask=="jobs/z.png" &&
            dual.use_snapback && !dual.snap.shade_match && dual.channel==MaskChannel::Green && dual.needs_negative());
    auto guided = parse(R"({"prompt":"tea","sampler":"euler_cfg_pp","negative":"coffee"})");
    require(guided.needs_negative() && guided.evaluates_negative());
    auto history = parse(R"({"prompt":"tea","sampler":"cfgpp_ud10_ab","negative":"coffee"})");
    require(history.needs_negative() && history.unit_cfg_fallback() && !history.evaluates_negative());
    history.cfg = 1.5f;
    require(history.evaluates_negative() && !history.unit_cfg_fallback());
    auto custom = parse(R"({"prompt":"","scheduler":"custom","sigmas":[0.9,0.3,0],"sampler":"heun"})");
    require(custom.schedule.eval_sigmas.size()==3);
    auto layout = parse(R"({"structured":{"background":"yellow","elements":[{"type":"text","text":"T","bbox":[100,100,900,900]}]}})");
    require(layout.prompt.find("yellow")!=std::string::npos);
    reject(R"({"prompt":"hi","unknown":12})");
    reject(R"({"prompt":"hi","seed":-1})");
    reject(R"({"prompt":"hi","seed":18446744073709551616})");
    reject(R"({"prompt":"hi","seed":"18446744073709551616"})");
    reject(R"({"prompt":"hi","seed":12.5})");
    reject(R"({"prompt":"hi","name":"../out"})");
    reject(R"({"prompt":"hi","prompt":"there"})");
    reject(R"({"prompt":4})");
    reject(R"({"prompt":"hi","structured":{}})");
    reject(R"({"prompt":"hi","width":257})");
    reject(R"({"prompt":"hi","negative":"ignored"})");
    reject(R"({"prompt":"hi","snapback":true})");
    reject(R"({"prompt":"hi","noise_mask":"x"})");
    reject(R"({"prompt":"hi","mask":"x"})");
    reject(R"({"prompt":"hi","scheduler":"custom","sigmas":[1,0.5]})");
    reject(R"({"steps":12})");
    std::puts("PASS image CLI jobs, edit controls, seeds and malformed inputs");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
