// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Modified for XE Imagen: require single Studio headers and fixed-length bodies.

#pragma once

#include "http_worker_pool.hpp"

#include <algorithm>
#include <cctype>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>

namespace xe2 {

struct HttpRequest {
    std::string method;
    std::string path;
    bool keep_alive = false;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
};

inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

inline bool add_request_header(std::unordered_map<std::string, std::string>& headers,
                               const std::string& line) {
    const auto colon = line.find(':');
    if (colon == std::string::npos || colon == 0) return false;
    auto key = to_lower_ascii(line.substr(0, colon));
    if (std::ranges::any_of(key, [](unsigned char ch) {
        return !std::isalnum(ch) && std::string_view("!#$%&'*+-.^_`|~").find(ch) == std::string_view::npos;
    })) return false;

    const auto first = line.find_first_not_of(" \t", colon + 1);
    auto value = first == std::string::npos ? std::string() : line.substr(first, line.find_last_not_of(" \t") - first + 1);
    auto pos = headers.find(key);
    if (pos == headers.end()) {
        headers.emplace(std::move(key), std::move(value));
    } else if (key == "transfer-encoding" || key == "content-length" || key == "host" ||
               key == "origin" || key == "content-type" || key == "expect") {
        return false;
    } else if (key == "connection") {
        pos->second += "," + value;
    } else {
        pos->second = std::move(value);
    }
    return true;
}

inline bool connection_closes(const std::string& value) {
    std::istringstream names(to_lower_ascii(value));
    std::string name;
    while (std::getline(names, name, ',')) {
        const auto first = name.find_first_not_of(" \t");
        if (first != std::string::npos && name.substr(first, name.find_last_not_of(" \t") - first + 1) == "close")
            return true;
    }
    return false;
}

template <class Stop, class Read, class Handle, class ReadError>
void run_http_connection(int fd, const Stop& stop, Read read, const Handle& handle, const ReadError& read_error,
                         double keep_alive_idle_seconds = 15.0) {
    timeval timeout{30, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
    int no_delay = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &no_delay, sizeof(no_delay));

    constexpr int max_requests = 100;
    std::string read_ahead;
    for (int n = 1; n <= max_requests && !stop(); ++n) {
        if (n > 1 && read_ahead.empty() && !wait_keepalive(fd, stop, keep_alive_idle_seconds)) return;
        HttpRequest req;
        if (const int rc = read(fd, req, read_ahead)) {
            if (!stop() && !peer_disconnected(fd)) read_error(rc);
            return;
        }
        bool reused = false;
        handle(fd, req, req.keep_alive && n < max_requests, reused);
        if (!reused) return;
    }
}

} // namespace xe2
