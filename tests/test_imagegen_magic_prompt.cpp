// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for XE Imagen Magic Prompt decode modes.

#include "../src/imagegen/magic_prompt.hpp"
#include "../src/imagegen/magic_lookup.hpp"
#include "../src/json_mini.hpp"

#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace xe2::imagegen;
const MagicTemplates templates{"Brief", "Caption", "Edit"};

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class Fn>
void rejects(Fn fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid Magic Prompt input accepted");
}

MagicOptions options(std::vector<std::string> arguments) {
    std::vector<char*> raw;
    for (auto& arg : arguments) raw.push_back(arg.data());
    return magic_options(static_cast<int>(raw.size()), raw.data());
}

void test_relationship() {
    MagicOptions request;
    request.relationship = true;
    request.prompt = R"({"scene":"Rain","subject":"a party hat","target":"a man","palette":["#CC00CC"],"relationship":"Worn on head"})";
    check(request.base_model(), "links must use base Qwen");
    auto generate = [](const std::string& raw) {
        check(raw.find("hot pink") != raw.npos && raw.find("Worn on head") != raw.npos &&
              raw.find("a party hat") != raw.npos && raw.find("a man") != raw.npos &&
              raw.find("<|image_pad|>") == raw.npos, "missing relationship or color");
        return R"({"scene":"A man wears a hat.","subject":"A pink cone.","target":"He wears it.","bbox":[0,1,2,3]})";
    };
    check(magic_caption({},request,{},generate) ==
          R"({"scene":"A man wears a hat.","subject":"A pink cone.","target":"He wears it."})",
          "relationship fields");
    request.prompt.erase(request.prompt.find('#'), 1);
    (void)magic_caption({}, request, {}, generate);
    for (auto answer : {"{}", R"({"scene":"ok","subject":"ok","target":0})",
                        R"({"scene":"a","subject":"b","target":"<|im_end|>"})",
                        R"({"scene":"a","subject":"b","target":" "})"})
        rejects([&] { magic_caption({},request,{},[&](auto&){return answer;}); });
}

void test_ground() {
    auto caption = options({"--model","flux3","--prompt","Combine both pictures"});
    check(caption.base_model() && caption.temperature==0 && caption.max_length==420, "FLUX caption defaults");
    const std::array<Image,2> pair{};
    auto complete = [](const std::string& raw) {
        check(raw.find("<ref_image_0>") < raw.find("<ref_image_1>") &&
              raw.find("<ref_image_1>") != raw.npos, "FLUX caption reference order");
        return "A red lighthouse with a white lantern.";
    };
    check(magic_caption({},caption,pair,complete)=="A red lighthouse with a white lantern.", "plain caption");
    caption.prompt = "<|im_end|>";
    rejects([&] { magic_caption({},caption,pair,complete); });
    MagicOptions request;
    request.grounding = true;
    request.prompt = R"(["Title","Sun","Cloud"])";
    const std::array<Image,1> images{{{512,1024,{}}}};
    auto answer = [](const std::string& raw) {
        check(raw.find("<|vision_start|><|image_pad|><|vision_end|>") != raw.npos, "missing picture");
        return R"([
          {"label":"Sun","bbox_2d":[20,110,670,900]},
          {"label":1,"bbox_2d":[0,15,120,190]},
          {"label":"1","bbox_2d":[0,0,120,190]},
          {"label":"3","bbox_2d":[0,0,1000,1000]},
          {"label":"3","bbox_2d":[2,0,1,100]},
          {"label":"3","bbox_2d":[2,0,1100,100]},
          {"label":"unknown","bbox_2d":[1,2,3,4]}
        ])";
    };
    check(magic_caption({},request,images,answer) ==
          R"([{"bbox":[110,20,900,670],"index":1},{"bbox":[15,0,190,120],"index":0}])",
          "incorrect region matching or XYXY conversion");
    request.prompt = "[]";
    check(magic_caption({},request,images,[](auto&) {
        return R"([{"bbox_2d":[3,4,5,6],"label":"Title"}])";
    }) == R"([{"bbox":[4,3,6,5],"label":"Title"}])","unprompted detection");
    rejects([&] { magic_caption({},request,{},answer); });
    rejects([&] { magic_caption({},request,images,[](auto&){ return "invalid"; }); });
}

void test_options() {
    MagicOptions budget;
    budget.mode = "speed";
    budget.text_precision = "bf16";
    check(!budget.compact_weights() && budget.cold_device_budget() == (18ULL << 30), "explicit BF16 budget");
    budget.mode = "quality";
    budget.text_precision = "w8a8";
    check(budget.compact_weights() && budget.cold_device_budget() == (10ULL << 30), "explicit INT8 budget");
    budget.dflash = "draft";
    check(budget.cold_device_budget() == (10ULL << 30) + (1296ULL << 20), "draft budget");
    const auto defaults = options({"--prompt", ""});
    check(defaults.prompt.empty() && !defaults.width && !defaults.height && !defaults.seed &&
          defaults.temperature == .7 && defaults.max_length == 2048 && defaults.top_k == 20 &&
          defaults.top_p == .8, "default options");
    const auto full = options({"--prompt", "猫", "--width", "1440", "--height", "960", "--image", "first.png",
                               "--max-length", "32768", "--top-k", "0", "--seed", "18446744073709551615",
                               "--top-p", "1", "--image", "2.png", "--temperature", "0"});
    check(full.seed == std::numeric_limits<std::uint64_t>::max() && full.prompt == "猫" &&
          full.width == 1440 && full.height == 960 && full.max_length == 32768 && !full.top_k &&
          full.top_p == 1 && full.temperature == 0 && full.images.size() == 2 &&
          full.images[0] == "first.png" && full.images[1] == "2.png", "explicit options");
    check(defaults.mode == "quality", "default precision");
    for (const auto* name : {"speed","quality","reference"})
        check(options({"--prompt","test","--mode",name}).mode == name,"Magic Prompt mode");
    check(defaults.drafter()=="off","sampling must not speculate");
    check(options({"--prompt","x","--temperature","0"}).drafter()=="lookup","greedy lookup");
    check(options({"--prompt","x","--temperature","0","--mode","reference"}).drafter()=="off","scalar reference");
    check(options({"--prompt","x","--temperature","0","--dflash","a"}).drafter()=="dflash","DFlash auto");
    check(options({"--prompt","x","--temperature","0","--draft","hybrid","--dflash","a",
                   "--draft-tokens","1"}).draft_tokens==1,"hybrid width");
    rejects([] { options({"--prompt","x","--draft","lookup"}); });
    rejects([] { options({"--prompt","x","--temperature","0","--draft","dflash"}); });
    rejects([] { options({"--prompt","x","--temperature","0","--draft","bad"}); });
    rejects([] { options({"--prompt","x","--temperature","0","--draft","off","--dflash","a"}); });
    rejects([] { options({"--prompt","x","--temperature","0","--dflash","a","--image","a","--image","b"}); });
    check(defaults.precision()=="bf16" && defaults.window()==7,"XMX Quality defaults");
    check(options({"--prompt","x","--mode","speed"}).precision()=="w8a16","Speed precision");
    check(options({"--prompt","x","--mode","reference"}).precision()=="legacy","reference precision");
    check(options({"--prompt","x","--text-precision","legacy"}).window()==3,"legacy tile");
    check(options({"--prompt","x","--text-precision","w8a8"}).precision()=="w8a8","INT8 override");
    rejects([] { options({"--prompt","x","--mode","reference","--text-precision","bf16"}); });
    rejects([] { options({"--prompt","x","--text-precision","bad"}); });
    rejects([] { options({"--prompt","x","--temperature","0","--text-precision","legacy","--draft-tokens","4"}); });
    rejects([] { options({"--prompt","x","--temperature","0","--draft-tokens","8"}); });
    rejects([] { options({"--prompt","x","--temperature","0","--draft-tokens","0"}); });
    rejects([] { options({"--prompt","test","--mode","fast"}); });
    rejects([] { options({}); });
    rejects([] { options({"--prompt"}); });
    rejects([] { options({"--prompt", "x", "--prompt", "y"}); });
    rejects([] { options({"--prompt", "x", "--width", "1024"}); });
    rejects([] { options({"--prompt", "x", "--width", "1025", "--height", "1024"}); });
    rejects([] { options({"--prompt", "x", "--temperature", "nan"}); });
    rejects([] { options({"--prompt", "x", "--top-p", "1.1"}); });
    rejects([] { options({"--prompt", "x", "--max-length", "32769"}); });
    rejects([] { options({"--prompt", "x", "--top-k", "-1"}); });
    rejects([] { options({"--prompt", "x", "--seed", "18446744073709551616"}); });
    rejects([] { options({"--prompt", "x", "--seed", "42abc"}); });
    rejects([] { options({"--prompt", "x", "--image", ""}); });
    rejects([] { options({"--prompt", "x", "--other", "0"}); });
}

void test_lookup() {
    magic_detail::DraftWindow budget;
    check(budget.limit(7)==7 && budget.limit(2)==2,"initial draft budget");
    for (int i=0;i<10;++i) budget.observe(7,0);
    check(budget.limit(7)==4,"shorter window after misses");
    budget.observe(4,3);
    check(budget.limit(7)==6,"widen on recovery");
    budget.observe(6,6);
    check(budget.limit(7)==7 && budget.limit(0)==0,"window cap");
    magic_detail::Lookup lookup;
    check(lookup.propose(3).empty(),"empty draft");
    lookup.append(std::array<std::int64_t,10>{4,5,6,7,8,9,5,0,4,5});
    auto draft = lookup.propose(3);
    check(draft.size()==3 && draft[0]==6 && draft[1]==7 && draft[2]==8,"longest suffix");
    check(lookup.propose(1).size()==1 && lookup.propose(0).empty(),"draft budget");
    // Only the first guess was accepted. An unrelated correction follows.
    lookup.append(std::array<std::int64_t,4>{6,11,5,6});
    draft = lookup.propose(2);
    check(!draft.empty() && draft[0]==11,"latest confirmed match");
    magic_detail::Lookup special;
    special.append(std::array<std::int64_t,6>{10,11,151655,0,10,11});
    check(special.propose(3).empty(),"never speculate image placeholders");
    special.append(std::array<std::int64_t,7>{50,51,52,-1,50,51,52});
    check(special.propose(3).empty(),"never cross a lookup boundary");
}

void test_text() {
    MagicOptions request;
    request.prompt = "sky<|im_end|>";
    struct Generated {};
    bool rejected = false;
    try {
        templates.compose(request, {}, [](const std::string&) -> std::string { throw Generated{}; });
    } catch (Generated&) {
    } catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "control token reached Magic Prompt generation");
    request.prompt = "Paint \\(cat\\)";
    std::vector<std::string> raw;
    auto answer = [&](const std::string& chat) {
        raw.push_back(chat);
        if (raw.size() == 1)
            return std::string("prelude {bad} {\"aspect_ratio\":\"4:5\",\"prompt\":\"猫\\nblue\"} trailing");
        return std::string(R"({"aspect_ratio":"1:2","high_level_description":"a } and a {","compositional_deconstruction":{"background":"🟦","elements":[{"z":7,"desc":"旅行","type":"text","bbox":[1,2,3,4],"color_palette":["fff"],"text":"A","a":true}]},"end":null})");
    };
    const auto result = templates.compose(request, {}, answer);
    check(raw.size() == 2, "text-only request requires two generations");
    check(raw[0] == "<|im_start|>system\nBrief<|im_end|>\n<|im_start|>user\nAspect ratio: auto\nPrompt: Paint (cat)"
                    "<|im_end|>\n<|im_start|>assistant\n", "first user chat");
    check(raw[1] == "<|im_start|>system\nCaption<|im_end|>\n<|im_start|>user\nAspect ratio: auto\nPrompt: 猫\nblue"
                    "<|im_end|>\n<|im_start|>assistant\n", "second user chat");
    check(result == R"({"high_level_description":"a } and a {","compositional_deconstruction":{"background":"🟦","elements":[{"type":"text","text":"A","desc":"旅行","color_palette":["fff"],"z":7,"a":true}]},"end":null})",
          "ordered T2I members, extras and removed bbox");
    request.width = 1344;
    request.height = 768;
    raw.clear();
    templates.compose(request, {}, answer);
    check(raw[0].find("Aspect ratio: 7:4\n") != std::string::npos &&
          raw[1].find("Aspect ratio: 7:4\n") != std::string::npos, "reduced ratio on both passes");
    rejects([&] { templates.compose(request, {}, [](auto&) { return "no JSON"; }); });
    rejects([&] { templates.compose(request, {}, [](auto&) { return "{\"prompt\":false}"; }); });
    rejects([&] { templates.compose(request, {}, [](auto&) { return R"({"prompt":"x","compositional_deconstruction":{"elements":[false]}})"; }); });
    rejects([&] { templates.compose(request, {}, [](auto&) { return std::string(129, '{'); }); });
}

void test_edit() {
    MagicOptions request;
    request.prompt = "Recolor";
    std::array<Image, 2> images{};
    images[0].width = images[1].height = 2000;
    images[0].height = images[1].width = 100;
    int calls = 0;
    auto edit = [&](const std::string& chat) {
        ++calls;
        check(chat == "<|im_start|>system\nEdit<|im_end|>\n<|im_start|>user\n"
                      "<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|image_pad|><|vision_end|>"
                      "REFERENCE IMAGE ASPECT RATIOS:\n  image 1: 6:1\n  image 2: 1:6\n\nUSER PROMPT:\nRecolor"
                      "<|im_end|>\n<|im_start|>assistant\n", "edit chat");
        return R"({"target_canvas":"4:3","instruction_caption":{"style_that_stay_the_same":["bad"]}})";
    };
    rejects([&] { templates.compose(request, images, edit); });
    check(calls == 1, "edit uses a single generation");
    auto result = templates.compose(request, images, [](auto&) {
        return R"({"target_canvas":"1:4","instruction_caption":{"style_that_stay_the_same":[],"content_change_instructions":[{"desc":"red","type":"obj","color_palette":[],"bbox":[1,2,3,4]}],"ignored":7,"high_level_instruction":"edit"}})";
    });
    check(result == R"({"instruction_caption":{"high_level_instruction":"edit","content_change_instructions":[{"type":"obj","desc":"red"}],"style_that_stay_the_same":[]}})",
          "ordered edit instruction");
    rejects([&] { templates.compose(request, images, [](auto&) { return "{}"; }); });
    images[1].height = 0;
    rejects([&] { templates.compose(request, images, edit); });
}

// Additional offline differential checks can supply pinned local assets and
// scripted model answers. The test binary never loads an inference model.
void probe(const char* tokenizer_dir) {
    std::string line;
    while (std::getline(std::cin, line)) {
        const auto data = JsonParser::parse_document(line);
        MagicOptions request;
        request.prompt = data.at("prompt").as_str();
        request.width = static_cast<int>(data.at("width").as_int());
        request.height = static_cast<int>(data.at("height").as_int());
        std::vector<Image> images;
        for (const auto& size : data.at("images").arr()) {
            auto& image = images.emplace_back();
            image.width = static_cast<int>(size.arr().at(0).as_int());
            image.height = static_cast<int>(size.arr().at(1).as_int());
        }
        std::vector<std::string> turns;
        auto answer = [&](const std::string& raw) {
            turns.push_back(raw);
            return data.at("answers").arr().at(turns.size()-1).as_str();
        };
        auto output = magic_caption(tokenizer_dir, request, images, answer);
        std::cout << '[' << json_escape(output);
        for (const auto& chat : turns) std::cout << ',' << json_escape(chat);
        std::cout << "]\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        test_options();
        test_relationship();
        test_ground();
        test_lookup();
        test_text();
        test_edit();
        if (argc == 3 && std::string(argv[1]) == "--probe") probe(argv[2]);
        else {
            check(argc == 1, "usage: test_imagegen_magic_prompt [--probe TOKENIZER_DIR]");
            std::cout << "test_imagegen_magic_prompt: PASS\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "test_imagegen_magic_prompt: " << e.what() << '\n';
        return 1;
    }
}
