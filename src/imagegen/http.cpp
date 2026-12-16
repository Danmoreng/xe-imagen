// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Adapted from xe-serve src/http_server.cpp for the loopback Studio API.
// Keep the upstream connection loop and worker pool, with no text-model dependencies.
#include "server.hpp"
#include "http_connection.hpp"

#include <atomic>
#include <charconv>
#include <csignal>
#include <iostream>
#include <system_error>

namespace xe2::imagegen {
namespace {
// Shutdown flag written from a signal handler and read from every connection thread. It must be a
// lock-free atomic: that is the only object the C++ standard lets a handler and other threads share
// without a data race, and a plain volatile integer gives no such guarantee.
std::atomic<int> g_stop_server{0};
static_assert(std::atomic<int>::is_always_lock_free, "stop flag must be lock-free to be signal-safe");

void handle_signal(int) {
    g_stop_server.store(1, std::memory_order_relaxed);
}


using xe2::to_lower_ascii;

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (sent < len) {
        if (stop_requested() || std::chrono::steady_clock::now() >= deadline) return false;
        pollfd p{fd, POLLOUT, 0};
        auto ready = ::poll(&p, 1, 200);
        if (!ready || (ready < 0 && errno == EINTR)) continue;
        if (ready < 0 || !(p.revents & POLLOUT)) return false;
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

const char* http_status_text(unsigned status) {
    switch (status) {
        case 200: return "OK";
        case 202: return "Accepted";
        case 400: return "Bad Request";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 409: return "Conflict";
        case 410: return "Gone";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 415: return "Unsupported Media Type";
        case 417: return "Expectation Failed";
        case 429: return "Too Many Requests";
        case 503: return "Service Unavailable";
        default: return "Internal Server Error";
    }
}

bool send_http_body(int fd, const Response& response, bool keep_alive) {
    const bool render = response.code == 200 && response.cache == CachePolicy::PrivateRender;
    std::ostringstream oss;
    oss << "HTTP/1.1 " << response.code << " " << http_status_text(response.code) << "\r\n"
        << "Content-Type: " << response.mime << "\r\n"
        << "Content-Length: " << response.body.size() << "\r\n"
        << "Cache-Control: " << (render ? "private, max-age=604800, immutable" : "no-store") << "\r\n"
        << "X-Content-Type-Options: nosniff\r\n"
           "Referrer-Policy: no-referrer\r\n"
           "Content-Security-Policy: default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
           "script-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'\r\n"
        << (keep_alive ? "Connection: keep-alive\r\nKeep-Alive: timeout=15, max=100\r\n" : "Connection: close\r\n")
        << "\r\n";
    return send_str(fd, oss.str()) && send_str(fd, response.body);
}

void send_http_error(int fd, unsigned code) {
    std::string message = http_status_text(code);
    switch (code) {
        case 403: message = "Use the local server origin"; break;
        case 405: message = "Expected GET or POST"; break;
        case 411: message = "Expected a single Content-Length"; break;
        case 413: message = "Check header size and request limit for this route"; break;
        case 415: message = "Use application/json"; break;
    }
    send_http_body(fd, {code, "{\"error\":\"" + message + "\"}"}, false);
}

constexpr size_t kMaxHeaderBytes = 16 * 1024;
constexpr size_t kMaxBodyBytes = 16 * 1024 * 1024;

// Validate the Studio origin and declared body before accepting any upload.
size_t body_limit(std::string_view path) {
    if (path == "/v1/images" || path == "/v1/expand" || path == "/v1/ground" ||
        path == "/v1/gallery/reference" || path == "/v1/gallery/migrate")
        return kMaxBodyBytes;
    if (path == "/v1/gallery/search" || path == "/v1/gallery/update" || path == "/v1/relate")
        return 16 * 1024;
    return 1024;
}

int check_headers(const HttpRequest& req, const std::string& port, size_t& content_len) {
    const auto& h = req.headers;
    auto host = h.find("host");
    if (host == h.end() || (host->second != "127.0.0.1:" + port && host->second != "localhost:" + port))
        return 403;
    if (auto origin = h.find("origin"); origin != h.end() && origin->second != "http://" + host->second)
        return 403;
    if (h.contains("transfer-encoding")) return 411;
    if (auto it = h.find("content-length"); it != h.end()) {
        const auto& value = it->second;
        const auto end = value.data() + value.size();
        const auto [p, ec] = std::from_chars(value.data(), end, content_len);
        if (p != end || ec != std::errc{}) return 400;
        if (content_len > body_limit(req.path)) return 413;
    }
    if (req.method == "GET") return content_len ? 400 : 0;
    if (req.method != "POST") return 405;
    auto type = h.find("content-type");
    if (type == h.end()) return 415;
    auto mime = type->second.substr(0, type->second.find(';'));
    mime.erase(mime.find_last_not_of(" \t") + 1);
    if (to_lower_ascii(mime) != "application/json") return 415;
    if (!h.contains("content-length")) return 411;
    return content_len ? 0 : 400;
}

int read_http_request(int fd, HttpRequest& req, std::string& read_ahead, const std::string& port) {
    std::string raw;
    raw.swap(read_ahead);
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = raw.find("\r\n\r\n");
    const auto t_start = std::chrono::steady_clock::now();
    bool headers_done = false;
    auto read_expired = [&]() {
        const double budget = headers_done ? 30.0 : 15.0;
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() > budget;
    };
    // Waits for the next bytes in short slices so a shutdown is noticed even when the peer never
    // sends anything (a blocking recv would hold its thread, and the drain, for the socket timeout).
    // Returns 0 with n > 0 on data, otherwise the HTTP status to reply with.
    auto recv_step = [&](ssize_t& n) -> int {
        while (true) {
            if (stop_requested()) return 503;
            if (read_expired()) return 408;
            pollfd pfd{fd, POLLIN, 0};
            int pr = ::poll(&pfd, 1, 200);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return 400;
            }
            if (pr == 0) continue;
            n = ::recv(fd, buf, sizeof(buf), 0);
            if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
            return n > 0 ? 0 : 400;
        }
    };

    while (hdr_end == std::string::npos) {
        ssize_t n = 0;
        int st = recv_step(n);
        if (st != 0) return st;
        raw.append(buf, (size_t)n);
        hdr_end = raw.find("\r\n\r\n");
        if (hdr_end == std::string::npos && raw.size() > kMaxHeaderBytes) return 413;
    }
    if (hdr_end > kMaxHeaderBytes) return 413;
    headers_done = true;

    std::string hdr_block = raw.substr(0, hdr_end);
    std::string rest = raw.substr(hdr_end + 4);

    size_t line_end = hdr_block.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdr_block : hdr_block.substr(0, line_end);
    {
        for (unsigned char c : req_line) if (c < 32 || c == 127) return 400;
        auto first = req_line.find(' ');
        auto last = req_line.rfind(' ');
        if (!first || first == req_line.npos || last <= first + 1 || req_line[first+1] != '/' ||
            req_line.find(' ', first + 1) != last) return 400;
        req.method = req_line.substr(0, first);
        req.path = req_line.substr(first+1, last-first-1);
        auto version = req_line.substr(last+1);
        if (version != "HTTP/1.1" && version != "HTTP/1.0") return 400;
        req.keep_alive = version == "HTTP/1.1";
        size_t qpos = req.path.find('?');
        if (qpos != std::string::npos) req.path = req.path.substr(0, qpos);
    }

    size_t pos = (line_end == std::string::npos) ? hdr_block.size() : line_end + 2;
    while (pos < hdr_block.size()) {
        size_t next = hdr_block.find("\r\n", pos);
        std::string line = (next == std::string::npos) ? hdr_block.substr(pos) : hdr_block.substr(pos, next - pos);
        pos = (next == std::string::npos) ? hdr_block.size() : next + 2;
        for (unsigned char c : line) if ((c < 32 && c != 9) || c == 127) return 400;
        if (!xe2::add_request_header(req.headers, line)) return 400;
    }
    if (auto it = req.headers.find("connection"); it != req.headers.end())
        req.keep_alive = req.keep_alive && !xe2::connection_closes(it->second);

    size_t content_len = 0;
    if (int status = check_headers(req, port, content_len)) return status;
    if (auto it = req.headers.find("expect"); it != req.headers.end()) {
        if (to_lower_ascii(it->second) != "100-continue" || !content_len) return 417;
        if (content_len > rest.size() && !send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n")) return 400;
    }
    while (rest.size() < content_len) {
        ssize_t n = 0;
        int st = recv_step(n);
        if (st != 0) return st;
        rest.append(buf, (size_t)n);
    }
    read_ahead = rest.substr(content_len);
    rest.resize(content_len);
    req.body = std::move(rest);
    return 0;
}
} // namespace

bool stop_requested() noexcept {
    return g_stop_server.load(std::memory_order_relaxed) != 0;
}

void install_server_signals() {
    g_stop_server.store(0, std::memory_order_relaxed);
    struct sigaction action{};
    sigemptyset(&action.sa_mask);
    action.sa_handler = SIG_IGN;
    if (::sigaction(SIGPIPE, &action, nullptr))
        throw std::system_error(errno, std::generic_category(), "sigaction SIGPIPE");
    action.sa_handler = handle_signal;
    if (::sigaction(SIGINT, &action, nullptr) || ::sigaction(SIGTERM, &action, nullptr))
        throw std::system_error(errno, std::generic_category(), "sigaction shutdown");
}

int listen_local(unsigned short port, Route route) {
    const int srv_fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (srv_fd < 0) throw std::system_error(errno, std::generic_category(), "socket");
    struct Listener {
        int fd;
        ~Listener() { ::close(fd); }
    } listener{srv_fd};
    int opt = 1;
    ::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::bind(srv_fd, (sockaddr*)&addr, sizeof(addr)) < 0)
        throw std::system_error(errno, std::generic_category(), "bind");
    if (::listen(srv_fd, 64) < 0)
        throw std::system_error(errno, std::generic_category(), "listen");
    socklen_t len = sizeof(addr);
    if (::getsockname(srv_fd, (sockaddr*)&addr, &len) < 0)
        throw std::system_error(errno, std::generic_category(), "getsockname");
    const auto bound_port = std::to_string(ntohs(addr.sin_port));

    auto handle_request = [&](int fd, const HttpRequest& req, bool keep_alive, bool& reused) {
        try {
            auto reply = route(req.method == "POST", req.path, req.body);
            reused = send_http_body(fd, reply, keep_alive) && keep_alive;
        } catch (const std::exception& e) {
            std::cerr << "Studio HTTP handler failed: " << e.what() << '\n';
            send_http_error(fd, 500);
        }
    };
    auto handle_client = [&](int cfd, int served) {
        return xe2::run_http_connection(cfd, served, stop_requested,
            [&](int fd, HttpRequest& req, std::string& ra) {
                return read_http_request(fd, req, ra, bound_port);
            },
            handle_request, [&](int rc) { send_http_error(cfd, rc); });
    };

    constexpr size_t workers = 16;
    xe2::HttpWorkerPool pool(workers, workers, handle_client);
    std::cout << "XE Imagen http://127.0.0.1:" << bound_port << "/" << std::endl;
    while (!stop_requested()) {
        if (!pool.poll_listener(srv_fd)) continue;
        // Drain a bounded burst before polling parked clients again.
        for (size_t i = 0; i < workers; ++i) {
            int cfd = ::accept4(srv_fd, nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK);
            if (cfd < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                if (errno == EINTR || errno == ECONNABORTED) continue;
                throw std::system_error(errno, std::generic_category(), "accept");
            }
            if (stop_requested()) {
                ::close(cfd);
                break;
            }
            if (!pool.enqueue(cfd)) xe2::HttpWorkerPool::reject(cfd);
        }
    }
    return 0;
}
} // namespace xe2::imagegen
