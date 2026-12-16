// SPDX-License-Identifier: Apache-2.0
#include "safetensors.hpp"
#include <cassert>
#include <filesystem>
#include <fstream>
#include <fcntl.h>
#include <sys/stat.h>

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
    setenv("XE_EVICT_WEIGHTS", "invalid", 1);
    try { store.open_dir(dir); assert(false); } catch (const std::runtime_error&) {}
    assert(!store.num_files());
    setenv("XE_EVICT_WEIGHTS", "oFf", 1);
    store.open_dir(dir);
    assert(store.has("a") && store.num_files() == 1);
    unsetenv("XE_EVICT_WEIGHTS");
    const auto* original = &store.get("a");
    const auto bad = dir / "b";
    const std::string partial = R"({"b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"c":null})";
    const uint64_t size = partial.size();
    std::ofstream(bad).write(reinterpret_cast<const char*>(&size), 8) << partial << "abcd";
    const auto descriptors = [] {
        auto files = fs::directory_iterator("/proc/self/fd");
        return std::distance(files, fs::directory_iterator{});
    };
    const auto count = descriptors();
    bool cloexec = false;
    for (auto& fd : fs::directory_iterator("/proc/self/fd")) {
        if (fs::read_symlink(fd.path()) == dir / "a")
            cloexec = (fcntl(std::stoi(fd.path().filename()), F_GETFD) & FD_CLOEXEC) != 0;
    }
    assert(cloexec);
    for (int i = 0; i < 10; ++i) {
        try { store.open_file(bad); assert(false); }
        catch (const std::runtime_error&) {}
        assert(store.num_files() == 1 && store.num_tensors() == 1);
        assert(&store.get("a") == original && original->data[0] == '1');
        assert(descriptors() == count);
    }
    std::ofstream(index) << R"({"weight_map":{"a":"a","b":"b"}})";
    try { store.open_dir(dir); assert(false); }
    catch (const std::runtime_error&) {}
    assert(store.num_files() == 0 && store.num_tensors() == 0);
    store.open_file(dir / "a");
    assert(store.get("a").file_idx == 0);
    const auto* first = &store.get("a");
    try { store.open_file(dir / "a"); assert(false); }
    catch (const std::runtime_error&) {}
    assert(store.num_files() == 1 && descriptors() == count);
    auto second = header;
    second[2] = 'b';
    std::ofstream(bad).write(reinterpret_cast<const char*>(&len), 8) << second << "5678";
    store.open_file(bad);
    assert(&store.get("a") == first && first->data[0] == '1');
    assert(store.get("b").file_idx == 1 && store.get("b").data[0] == '5');
    fs::copy_file(dir / "a", tmp.path / "outside");
    std::ofstream(index) << R"({"weight_map":{"a":"../outside"}})";
    bool rejected = false;
    try { store.open_dir(dir); }
    catch (const std::exception&) { rejected = true; }
    assert(rejected);
    fs::create_symlink(tmp.path / "outside", dir / "link");
    std::ofstream(index) << R"({"weight_map":{"a":"link"}})";
    try { store.open_dir(dir); assert(false); }
    catch (const std::invalid_argument&) {}
    fs::remove(index);
    fs::copy_file(dir / "a", dir / "model.safetensors");
    store.open_dir(dir);
    assert(store.num_tensors() == 1);
    auto reject_index = [&] {
        try { store.open_dir(dir); assert(false); } catch (const std::runtime_error&) {}
        assert(!store.num_files());
        fs::remove(index);
    };
    fs::create_symlink("missing", index);
    reject_index();
    std::ofstream(index) << "{}";
    fs::resize_file(index, (8u << 20) + 1);
    reject_index();
    assert(::mkfifo(index.c_str(), 0600) == 0);
    reject_index();
    assert(::mkfifo((dir / "pipe").c_str(), 0600) == 0);
    std::ofstream(index) << R"({"weight_map":{"a":"pipe"}})";
    reject_index();
}
