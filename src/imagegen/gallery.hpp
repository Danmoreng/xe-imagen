// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "embedding.hpp"
#include "server.hpp"
#include <deque>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sqlite3.h>

namespace xe2::imagegen {
class Gallery {
    using Json = nlohmann::json;
    using Path = std::filesystem::path;
    Path root, files, models;
    std::unique_ptr<sqlite3, decltype(&sqlite3_close)> db{nullptr, sqlite3_close};
    mutable std::mutex mutex;
    std::mutex queries, thumbnails, uploads;
    std::string epoch;
    uint64_t revision = 0;
    int indexed = 0, failed = 0;
    bool gpu_index;
    Embedder indexer, searcher;
    std::string backend;
    std::deque<std::string> remaining;
    Response search(std::string text, size_t limit);
    Response media(std::string_view path);
    Json status_locked() const;

  public:
    Gallery(Path output, Path model_dir, bool b70, std::string instance);
    Json status() const;
    void validate(const Json& recipe) const;
    void add(const std::string& id);
    // Only the engine's serial GPU owner may drive these methods.
    bool pending() const { return !remaining.empty(); }
    void index_next(bool leased);
    bool index_open() const { return !backend.empty(); }
    void close_index();
    Response handle(bool post, std::string_view path, const Json& data,
                    std::pair<int, int> (*upload)(const Json&, const Path&));
};
} // namespace xe2::imagegen
