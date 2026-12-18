// SPDX-License-Identifier: Apache-2.0
#include "imagegen/pins.hpp"
#include "gallery.hpp"
#include "file_io.hpp"
#include "snapback.hpp"
#include "verified.hpp"
#include <chrono>
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <fstream>
#include <iostream>
#include <numeric>
#include <cmath>
#include <set>
#include <queue>
#ifdef XE_IMAGEGEN_OPENSSL
#include <openssl/evp.h>
#endif

namespace xe2::imagegen {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Path = fs::path;

void check(bool valid, const char* msg = "Invalid gallery data") {
    if (!valid)
        throw std::invalid_argument(msg);
}
class Statement {
    sqlite3_stmt* p = nullptr;

  public:
    Statement(sqlite3* db, const char* sql) {
        check(sqlite3_prepare_v2(db, sql, -1, &p, nullptr) == SQLITE_OK, "Gallery database unavailable");
    }
    Statement(const Statement&) = delete;
    ~Statement() { sqlite3_finalize(p); }
    Statement& bind(int i, const std::string& s) {
        check(sqlite3_bind_text(p, i, s.data(), s.size(), SQLITE_TRANSIENT) == SQLITE_OK);
        return *this;
    }
    Statement& vector(const Vector768& v) {
        check(sqlite3_bind_blob(p, 2, v.data(), sizeof(v), SQLITE_TRANSIENT) == SQLITE_OK);
        return *this;
    }
    bool row() {
        auto r = sqlite3_step(p);
        check(r == SQLITE_ROW || r == SQLITE_DONE, "Gallery database operation failed");
        return r == SQLITE_ROW;
    }
    std::string text(int i = 0) {
        const auto* data = sqlite3_column_text(p, i);
        check(data != nullptr, "Gallery text unavailable");
        return {reinterpret_cast<const char*>(data), size_t(sqlite3_column_bytes(p, i))};
    }
    int number(int i) { return sqlite3_column_int(p, i); }
    float similarity(const Vector768& q) {
        Vector768 v;
        check(sqlite3_column_bytes(p, 1) == sizeof(v));
        auto* blob = sqlite3_column_blob(p, 1);
        check(blob != nullptr, "Gallery embedding unavailable");
        std::memcpy(v.data(), blob, sizeof(v));
        return std::inner_product(q.begin(), q.end(), v.begin(), 0.f);
    }
};
Response json(const Json& v) { return {200, v.dump()}; }
Response missing() { return {404, R"({"error":"Gallery item not found"})"}; }
bool id_ok(std::string_view s) { return s.size() == 32 && s.find_first_not_of("0123456789abcdef") == s.npos; }
bool ref_ok(std::string_view s) {
    if (s.starts_with("ref-"))
        return id_ok(s.substr(4));
    return s.size() == 36 && s.find_first_not_of("0123456789abcdef-") == s.npos;
}
// A gallery can also contain historical or manually imported directories.
// Only unlink known render artifacts, never follow a replaced directory or
// recursively delete unrecognized files. Missing files are safe on retry.
struct RenderDirectory {
    int fd;
    explicit RenderDirectory(const Path& path) : fd(::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)) {
        check(fd >= 0 || errno == ENOENT, "Unsafe or inaccessible gallery directory");
    }
    RenderDirectory(const RenderDirectory&) = delete;
    ~RenderDirectory() { if (fd >= 0) ::close(fd); }
    void erase(const char* name) const {
        if (fd >= 0 && ::unlinkat(fd, name, 0) && errno != ENOENT)
            throw std::runtime_error("Cannot delete gallery file");
    }
};

// hidden=1 is a legacy hide, never authorization to delete. Only a new
// permanent deletion can write hidden=2, which survives an interrupted unlink.
void erase_render(sqlite3* db, const Path& root, const std::string& id) {
    check(id_ok(id));
    auto dir = root / id;
    RenderDirectory render(dir), cache(root / "gallery-files");
    Statement(db, "UPDATE images SET hidden=2 WHERE id=? AND hidden=0").bind(1, id).row();
    cache.erase((id + ".thumb.png").c_str());
    for (auto file : {"0-image.png", "0-image-raw.png", "0-image.json", "studio.json",
                      "report.json", "caption.json", "pass-0.txt", "pass-1.txt"})
        render.erase(file);
    if (::rmdir(dir.c_str()) && errno != ENOENT && errno != ENOTEMPTY)
        throw std::runtime_error("Cannot remove gallery directory");
    Statement(db, "DELETE FROM images WHERE id=? AND hidden=2").bind(1, id).row();
}

bool regular(const Path& p) { return fs::is_regular_file(fs::symlink_status(p)); }
std::string bytes(const std::filesystem::path& path) {
    return read_regular_file_bounded(path, (path.extension() == ".png" ? 64u : 32u) << 20);
}
void verify(const Path& path, const char* expected) {
    const auto version = file_version(path);
    const Verification stamp(path, expected, version);
    if (stamp.hit())
        return;
    std::ifstream f(path, std::ios::binary);
    std::vector<uint8_t> buf(1 << 20);
#ifdef XE_IMAGEGEN_OPENSSL
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> hash(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    check(f && hash && EVP_DigestInit_ex(hash.get(), EVP_sha256(), nullptr));
    while (f.read(reinterpret_cast<char*>(buf.data()), buf.size()) || f.gcount())
        check(EVP_DigestUpdate(hash.get(), buf.data(), f.gcount()));
    Sha256Digest digest{};
    check(EVP_DigestFinal_ex(hash.get(), digest.data(), nullptr));
#else
    Sha256 hash;
    while (f.read(reinterpret_cast<char*>(buf.data()), buf.size()) || f.gcount())
        hash.update({buf.data(), size_t(f.gcount())});
    auto digest = hash.finish();
#endif
    check(f.eof() && sha256_hex(digest) == expected,
          "EmbeddingGemma 2 checksum mismatch");
    check(version == file_version(path), "Embedding model changed during verification");
    stamp.publish();
}
void annotations(Json& row, const Json& changes) {
    check(changes.is_object() && changes.dump().size() <= 65536);
    for (auto& [key, v] : changes.items()) {
        if (key == "favorite" || key == "pinned")
            check(v.is_boolean());
        else if (key == "rating")
            check(v.is_number_integer() && v >= 0 && v <= 5);
        else if (key == "keywords") {
            check(v.is_array() && v.size() <= 128);
            for (auto& s : v)
                check(s.is_string() && s.get_ref<const std::string&>().size() <= 512);
        } else if (key == "detections") {
            check(v.is_array() && v.size() <= 256);
            for (auto& d : v) {
                const auto& box = d.at("bbox");
                check(box.is_array() && box.size() == 4);
                for (auto& n : box)
                    check(n.is_number() && n >= 0 && n <= 1000);
                check(box[0] < box[2] && box[1] < box[3]);
                check(d.size() == 1u + d.contains("label") + d.contains("index"));
                if (d.contains("label"))
                    check(d["label"].is_string() && d["label"].get_ref<const std::string&>().size() <= 512);
                if (d.contains("index"))
                    check(d["index"].is_number_unsigned() && d["index"] < 256);
            }
        } else
            check(false);
        row[key] = v;
    }
}
} // namespace
void verify_gallery_models(const fs::path& models, bool images) {
    verify(models / "embeddinggemma-2-BF16.gguf",
           pins::gallery_embedding);
    if (images)
        verify(models / "mmproj-embeddinggemma-2-BF16.gguf", pins::gallery_projector);
}

Gallery::Gallery(Path output, Path model_dir, bool b70, std::string instance)
    : root(output), files(root / "gallery-files"), models(model_dir), epoch(instance), gpu_index(b70) {
    if (!models.empty()) {
        try {
            verify_gallery_models(models);
        } catch (const std::exception& e) {
            std::cerr << "Semantic search disabled. Check EmbeddingGemma 2 files. " << e.what() << '\n';
            models.clear();
        }
    }
    fs::create_directories(files);
    check(!fs::is_symlink(files) && !fs::is_symlink(root / "gallery.sqlite"));
    sqlite3* ptr = nullptr;
    for (auto name : {"gallery.sqlite-wal", "gallery.sqlite-shm", "gallery.sqlite-journal"})
        check(!fs::is_symlink(root / name), "Unsafe gallery sidecar");
    fs::remove(files / "thumbnail.tmp.png");
    const auto flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOFOLLOW;
    auto rc = sqlite3_open_v2((root / "gallery.sqlite").c_str(), &ptr, flags, nullptr);
    db.reset(ptr);
    check(rc == SQLITE_OK, "Cannot open gallery");
    sqlite3_busy_timeout(ptr, 1500);
    check(sqlite3_exec(ptr, R"(
    PRAGMA journal_mode=WAL;
    PRAGMA trusted_schema=OFF;
    PRAGMA secure_delete=ON;
    CREATE TABLE IF NOT EXISTS images(
      id TEXT PRIMARY KEY, data TEXT NOT NULL, hidden INTEGER DEFAULT 0,
      gemma2 BLOB, edited INTEGER DEFAULT 0);
    CREATE TABLE IF NOT EXISTS uploads(id TEXT PRIMARY KEY, data TEXT NOT NULL);
    )",
                       nullptr, nullptr, nullptr) == SQLITE_OK,
          "Cannot initialize gallery");
    {
        std::vector<std::string> interrupted;
        Statement rows(ptr, "SELECT id FROM images WHERE hidden=2");
        while (rows.row())
            interrupted.push_back(rows.text());
        for (const auto& id : interrupted) {
            try {
                erase_render(ptr, root, id);
            } catch (const std::exception& e) {
                std::cerr << "Gallery deletion incomplete: " << e.what() << '\n';
            }
        }
    }
    // A render is durable before registration. Repair interrupted publishes
    // and recover historical sidecars without reviving removed items.
    for (auto& entry : fs::directory_iterator(root)) {
        auto id = entry.path().filename().string();
        if (id_ok(id) && !entry.is_symlink() && entry.is_directory() &&
            regular(entry.path() / "0-image.png")) {
            try {
                add(id);
            } catch (const std::exception& e) {
                std::cerr << "Skipped gallery entry " << id << " " << e.what() << '\n';
            }
        }
    }
}

void Gallery::validate(const Json& recipe) const {
    check(recipe.is_object() && recipe.dump().size() <= 262144 && recipe.at("prompt").is_string());
    static const std::set<std::string> allowed{
        "prompt", "mode", "model", "precision", "cacheThreshold", "width", "height", "seed", "steps",
        "cfg", "denoise", "sampler", "scheduler", "sigmas", "negative", "snapback", "referenceIds",
        "init", "layoutEdit", "structured", "threshold", "blur", "feather", "shadeMatch", "layout",
        "referenceCache" // legacy Studio recipes
    };
    for (auto& [key, value] : recipe.items()) check(allowed.contains(key), "Unknown recipe field");
    const auto& ids = recipe.at("referenceIds");
    check(ids.is_array() && ids.size() <= 16);
    // Shared recipes are read by every client, including devices that did
    // not submit the job. Reject malformed editor state at admission.
    if (recipe.contains("layout")) {
        const auto& layout = recipe.at("layout");
        const auto& elements = layout.at("elements");
        check(elements.is_array() && elements.size() <= 256);
        for (auto k : {"high_level_description", "background", "style", "medium", "lighting", "aesthetics",
                       "art_style", "photo"})
            if (layout.contains(k))
                check(layout[k].is_string());
        for (const auto& region : elements) {
            check(region.at("type") == "obj" || region.at("type") == "text");
            check(region.at("desc").is_string() && region.at("text").is_string());
            const auto& colors = region.at("color_palette");
            check(colors.is_array() && colors.size() <= 16);
            for (const auto& item : colors) {
                check(item.is_string());
                auto color = std::string_view(item.get_ref<const std::string&>());
                if (color.empty()) continue;
                if (color.starts_with('#')) color.remove_prefix(1);
                check(color.size() == 6 && color.find_first_not_of("0123456789abcdefABCDEF") == color.npos);
            }
            for (auto flag : {"remove", "copy"})
                if (region.contains(flag)) check(region.at(flag).is_boolean());
            if (region.contains("reference_index"))
                check(region.at("reference_index").is_number_unsigned() && region.at("reference_index") < 10);
            for (auto k : {"bbox", "crop"}) {
                if (std::string_view(k) == "crop" && !region.contains(k))
                    continue;
                const auto& box = region.at(k);
                check(box.is_array() && box.size() == 4);
                for (const auto& n : box)
                    check(n.is_number());
            }
            if (region.contains("link")) {
                const auto& link = region.at("link");
                check(link.at("target").is_number_unsigned() && link["target"] < elements.size() &&
                      link.at("relationship").is_string());
                for (auto k : {"scene", "subject", "target"})
                    check(link.at("additions").at(k).is_string());
            }
        }
    }
    if (recipe.contains("layoutEdit") && !recipe["layoutEdit"].is_null()) {
        const auto& edit = recipe["layoutEdit"];
        check(edit.is_object() && edit.size() == 3 && !ids.empty() && edit.at("sourceId") == ids.front() &&
              edit.at("copy").is_boolean() && edit.at("keepDetails").is_boolean());
    }
    std::lock_guard lock(mutex);
    for (auto& id : ids)
        check(id.is_string() && ref_ok(id.get<std::string>()) &&
                  Statement(db.get(), "SELECT 1 FROM uploads WHERE id=?").bind(1, id).row(),
              "Missing shared reference");
}

void Gallery::add(const std::string& id) {
    check(id_ok(id));
    auto dir = root / id, file = dir / "0-image.png";
    std::lock_guard lock(mutex);
    Statement existing(db.get(), "SELECT hidden,gemma2 IS NOT NULL FROM images WHERE id=?");
    if (existing.bind(1, id).row()) {
        if (existing.number(0))
            return;
        if (existing.number(1)) {
            ++indexed;
            return;
        }
    } else {
        auto m = Json::parse(bytes(dir / "0-image.json"));
        auto has_recipe = regular(dir / "studio.json");
        auto r = has_recipe ? Json::parse(bytes(dir / "studio.json"))
                            : Json{{"prompt", m.at("prompt")}, {"referenceIds", Json::array()}};
        for (auto k : {"model", "width", "height", "steps", "cfg", "sampler", "scheduler", "denoise", "negative"})
            if (m.contains(k))
                r[k] = m[k];
        r["seed"] = m.at("seed").dump();
        r["precision"] = m.at("render_mode");
        r.erase("referenceCache"); // Older Studio recipes stored a per-job switch.
        r["cacheThreshold"] = m.value("cache_threshold", 0.0);
        if (!has_recipe && m.value("scheduler", "") == "custom" && m.contains("sigmas")) {
            auto s = m["sigmas"].dump();
            r["sigmas"] = s.substr(1, s.size() - 2);
        }
        auto when = std::chrono::file_clock::to_sys(fs::last_write_time(file));
        Json row = {{"id", id},
                    {"recipe", r},
                    {"created", std::chrono::duration<double>(when.time_since_epoch()).count()},
                    {"bytes", fs::file_size(file)},
                    {"generationTime", m.value("through_png_s", 0.)},
                    {"referenceCacheHits", m.value("reference_cache_hits", 0)},
                    {"legacy", !has_recipe},
                    {"missingInputs", !has_recipe && (!m["init"].is_null() || !m["reference"].empty())},
                    {"favorite", false},
                    {"pinned", false},
                    {"rating", 0},
                    {"keywords", Json::array()}};
        Statement(db.get(), "INSERT INTO images(id,data) VALUES(?,?)").bind(1, id).bind(2, row.dump()).row();
        ++revision;
    }
    if (!models.empty())
        remaining.push_back(id);
}
Json Gallery::status_locked() const {
    return {{"revision", epoch + std::to_string(revision)},
            {"semantic", !models.empty()},
            {"indexed", indexed},
            {"failed", failed},
            {"device", models.empty() ? "off"
                       : gpu_index    ? "b70"
                                      : "cpu"}};
}
Json Gallery::status() const {
    std::lock_guard lock(mutex);
    return status_locked();
}
void Gallery::close_index() {
    indexer.close();
    backend.clear();
}
void Gallery::index_next(bool leased) {
    auto id = remaining.front();
    remaining.pop_front();
    auto file = root / id / "0-image.png";
    try {
        {
            std::lock_guard lock(mutex);
            if (!Statement(db.get(), "SELECT 1 FROM images WHERE id=? AND hidden=0").bind(1, id).row())
                return;
        }
        check(!fs::is_symlink(file.parent_path()) && regular(file));
        std::string mode = leased && gpu_index ? "b70" : "cpu";
        if (mode != backend)
            close_index();
        backend = mode;
        Vector768 v;
        try {
            v = indexer.encode(models, mode, file.string());
        } catch (const InvalidGalleryImage&) {
            // A corrupt file is independent of the selected backend.
            throw;
        } catch (...) {
            if (mode != "b70")
                throw;
            std::cerr << "Gallery GPU unavailable. Using CPU.\n";
            close_index();
            {
                std::lock_guard lock(mutex);
                gpu_index = false;
            }
            backend = "cpu";
            v = indexer.encode(models, backend, file.string());
        }
        std::lock_guard lock(mutex);
        Statement(db.get(), "UPDATE images SET gemma2=?2 WHERE id=?1 AND hidden=0")
            .bind(1, id)
            .vector(v)
            .row();
        indexed += sqlite3_changes(db.get());
    } catch (const std::exception& e) {
        std::cerr << "Gallery index failed " << id << " " << e.what() << '\n';
        std::lock_guard lock(mutex);
        if (Statement(db.get(), "SELECT 1 FROM images WHERE id=? AND hidden=0").bind(1, id).row())
            ++failed;
    }
}
Response Gallery::search(std::string text, size_t limit) {
    check(limit > 0 && limit <= 4096, "Invalid result limit");
    check(!models.empty(), "Semantic search disabled");
    check(!text.empty() && text.find('\0') == text.npos && text.size() <= 768 && text.find_first_not_of(" \n\t\r") != text.npos,
          "Enter a short search query");
    std::unique_lock query(queries);
    auto q = searcher.encode(models, "query", text);
    query.unlock();
    using Hit = std::pair<float, std::string>;
    std::priority_queue<Hit, std::vector<Hit>, std::greater<Hit>> hits;
    {
        std::lock_guard lock(mutex);
        Statement list(db.get(), "SELECT id,gemma2 FROM images WHERE hidden=0 AND gemma2 IS NOT NULL");
        while (list.row()) {
            auto score = list.similarity(q);
            if (!std::isfinite(score)) continue;
            hits.emplace(score, list.text());
            if (hits.size() > limit) hits.pop();
        }
    }
    Json results = Json::array();
    while (!hits.empty()) {
        auto& [score, id] = hits.top();
        results.push_back({{"id", id}, {"score", score}});
        hits.pop();
    }
    std::reverse(results.begin(), results.end());
    return json({{"results", results}});
}
Response Gallery::media(std::string_view path) {
    auto part = path.find('/');
    if (part == path.npos || !path.ends_with(".png") || part + 5 >= path.size())
        return missing();
    auto kind = path.substr(0, part);
    bool ref = kind == "references";
    auto id = std::string(path.substr(part + 1, path.size() - part - 5));
    if (ref ? !ref_ok(id) : (!id_ok(id) || (kind != "media" && kind != "thumb")))
        return missing();
    std::unique_lock thumb_lock(thumbnails, std::defer_lock);
    {
        std::lock_guard lock(mutex);
        if (!Statement(db.get(), ref ? "SELECT 1 FROM uploads WHERE id=?"
                                     : "SELECT 1 FROM images WHERE id=? AND hidden=0")
                 .bind(1, id)
                 .row())
            return missing();
        if (kind == "thumb")
            thumb_lock.lock();
    }
    auto file = ref ? files / (id + ".png") : root / id / "0-image.png";
    if (fs::is_symlink(file.parent_path()) || !regular(file))
        return missing();
    if (kind == "thumb") {
        auto thumb = files / (id + ".thumb.png");
        if (!regular(thumb)) {
            auto img = load_image(file);
            double scale = std::min(1., 384. / std::max(img.height, img.width));
            auto temp = files / "thumbnail.tmp.png";
            fs::remove(temp);
            struct Cleanup {
                Path path;
                ~Cleanup() { std::error_code ec; fs::remove(path, ec); }
            } cleanup{temp};
            save_png(temp, resize_image(img, std::max(1, int(img.height * scale)),
                                        std::max(1, int(img.width * scale)), Resize::Area));
            fs::rename(temp, thumb);
        }
        file = thumb;
    }
    // Renders and thumbnails have unique job IDs. Upload IDs can be reused after deletion.
    return {200, bytes(file), "image/png", ref ? CachePolicy::NoStore : CachePolicy::PrivateRender};
}
Response Gallery::handle(bool post, std::string_view path, const Json& data,
                         std::pair<int, int> (*upload)(const Json&, const Path&)) {
    if (!post && !path.empty())
        return media(path);
    if (post && path == "search") {
        check(!data.contains("top_k") || data["top_k"].is_number_unsigned());
        return search(data.at("query"), data.value("top_k", size_t{256}));
    }
    // Serialize upload names and deletions separately from SQLite queries.
    std::unique_lock upload_lock(uploads, std::defer_lock);
    if (post && (path == "reference" || path == "remove-reference")) upload_lock.lock();
    std::unique_lock lock(mutex);
    if (!post) {
        Json result = status_locked();
        auto list = [&](const char* sql) {
            Statement rows(db.get(), sql);
            Json items = Json::array();
            while (rows.row())
                items.push_back(Json::parse(rows.text()));
            return items;
        };
        result["images"] = list("SELECT data FROM images WHERE hidden=0");
        result["references"] = list("SELECT data FROM uploads");
        return json(result);
    }
    auto id = data.at("id").get<std::string>();
    if (path == "reference" || path == "remove-reference") {
        check(ref_ok(id));
        auto file = files / (id + ".png");
        if (path == "remove-reference") {
            Statement rows(db.get(), "SELECT data FROM images WHERE hidden=0");
            while (rows.row()) {
                auto ids = Json::parse(rows.text()).at("recipe").at("referenceIds");
                check(std::find(ids.begin(), ids.end(), id) == ids.end(), "Image in use by a saved recipe");
            }
            Statement(db.get(), "DELETE FROM uploads WHERE id=?").bind(1, id).row();
            ++revision;
            fs::remove(file);
            return json({{"ok", true}});
        }
        auto name = data.at("name").get<std::string>();
        check(name.size() <= 1024);
        lock.unlock();
        auto tmp = files / "upload.tmp.png";
        fs::remove(tmp);
        try {
            const auto [width, height] = upload(data.at("png"), tmp);
            if (regular(file)) {
                check(bytes(tmp) == bytes(file), "Reference ID already in use");
                fs::remove(tmp);
                lock.lock();
                Statement q(db.get(), "SELECT data FROM uploads WHERE id=?");
                if (q.bind(1, id).row())
                    return {200, q.text()};
            } else {
                check(!fs::is_symlink(file));
            }
            if (!lock.owns_lock()) lock.lock();
            Json row = {{"id", id},
                        {"name", name},
                        {"width", width},
                        {"height", height},
                        {"created", std::chrono::duration_cast<std::chrono::milliseconds>(
                                        std::chrono::system_clock::now().time_since_epoch())
                                        .count()}};
            if (regular(tmp))
                fs::rename(tmp, file);
            row["bytes"] = fs::file_size(file);
            Statement(db.get(), "INSERT INTO uploads(id,data) VALUES(?,?)")
                .bind(1, id)
                .bind(2, row.dump())
                .row();
            ++revision;
            return json(row);
        } catch (...) {
            fs::remove(tmp);
            throw;
        }
    }
    if (!id_ok(id))
        return missing();
    Statement one(db.get(), "SELECT data,edited,gemma2 IS NOT NULL FROM images WHERE id=? AND hidden=0");
    if (!one.bind(1, id).row())
        return missing();
    if (path == "remove") {
        // A stale browser may still promise that the original stays on disk.
        check(data.value("permanent", false), "Reload Studio to confirm permanent deletion");
        std::lock_guard thumb_lock(thumbnails);
        erase_render(db.get(), root, id);
        indexed -= one.number(2);
    } else if (path == "update" || path == "migrate") {
        auto row = Json::parse(one.text());
        if (path == "migrate") {
            if (!row.at("legacy").get<bool>())
                return json({{"skipped", true}});
            auto recipe = data.at("recipe");
            for (auto k : {"seed", "width", "height", "precision"})
                if (row.at("recipe").contains(k)) recipe[k] = row.at("recipe").at(k);
            row["recipe"] = std::move(recipe);
            row["legacy"] = false;
            row["missingInputs"] = false;
        }
        if (path == "update" || !one.number(1))
            annotations(row, data.at("changes"));
        Statement(db.get(), "UPDATE images SET data=?,edited=1 WHERE id=?")
            .bind(1, row.dump())
            .bind(2, id)
            .row();
    } else
        return missing();
    ++revision;
    return json({{"ok", true}});
}
} // namespace xe2::imagegen
