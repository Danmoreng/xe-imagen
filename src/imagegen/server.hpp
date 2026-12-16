// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>

namespace xe2::imagegen {
int prepare_assets(const std::filesystem::path& manifest, const std::filesystem::path& comfy);
int serve(int argc, char** argv, bool worker);

enum class CachePolicy { NoStore, PrivateRender };
struct Response {
    unsigned code;
    std::string body;
    std::string mime = "application/json";
    CachePolicy cache = CachePolicy::NoStore;
};
using Route = std::function<Response(bool post, std::string_view path, const std::string& body)>;
void install_server_signals();
bool stop_requested() noexcept;
int listen_local(unsigned short port, Route route);
} // namespace xe2::imagegen
