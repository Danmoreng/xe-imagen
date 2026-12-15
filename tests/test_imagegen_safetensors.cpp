// SPDX-License-Identifier: Apache-2.0
#include "safetensors.hpp"
#include "regression.hpp"
#include <cassert>
#include <filesystem>
#include <fstream>

int main() {
    namespace fs = std::filesystem;
    char pattern[] = "/tmp/xe-shards-XXXXXX";
    if (!mkdtemp(pattern)) throw std::runtime_error("mkdtemp failed");
    struct Cleanup {
        fs::path path;
        ~Cleanup() { fs::remove_all(path); }
    } tmp{pattern};
    const auto dir = tmp.path / "model";
    fs::create_directory(dir);
    const auto index = dir / "model.safetensors.index.json";
    const std::string header = R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";
    const uint64_t len = header.size();
    std::ofstream(dir / "a").write(reinterpret_cast<const char*>(&len), 8) << header << "1234";
    std::ofstream(index) << R"({"weight_map":{"a":"a"}})";
    xe2::SafetensorsStore store;
    store.open_dir(dir);
    assert(store.has("a") && store.num_files() == 1);
    std::ofstream(dir / "b") << "bad";
    std::ofstream(index) << R"({"weight_map":{"a":"a","b":"b"}})";
    try { store.open_dir(dir); assert(false); }
    catch (const std::runtime_error&) {}
    pending(!store.num_files() && !store.num_tensors(), "partial shard state retained");
    fs::copy_file(dir / "a", tmp.path / "outside");
    std::ofstream(index) << R"({"weight_map":{"a":"../outside"}})";
    bool rejected = false;
    try { store.open_dir(dir); }
    catch (const std::exception&) { rejected = true; }
    pending(rejected, "shard outside model directory accepted");
}
