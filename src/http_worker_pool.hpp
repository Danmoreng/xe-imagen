// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <array>
#include <chrono>
#include <system_error>
#include <sys/eventfd.h>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

#include <cerrno>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace xe2 {

inline bool peer_disconnected(int fd) {
    constexpr short gone = POLLRDHUP | POLLHUP | POLLERR | POLLNVAL;
    pollfd pfd{fd, gone, 0};
    return ::poll(&pfd, 1, 0) > 0 && (pfd.revents & gone);
}

class HttpWorkerPool {
    using Clock = std::chrono::steady_clock;
    struct Client {
        int fd;
        int served;
        Clock::time_point expires{};
    };
    // A positive return gives the accept loop ownership until more data arrives.
    using Handle = std::function<int(int, int)>;
    static constexpr size_t idle_limit = 64;
    std::deque<Client> idle_;
    int wake_ = -1;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Client> pending_;
    std::set<int> active_;
    std::vector<std::thread> threads_;
    Handle handle_;
    size_t max_pending_;
    bool stopping_ = false;

    void run() {
        for (;;) {
            Client client;
            {
                std::unique_lock lock(mu_);
                cv_.wait(lock, [&] { return stopping_ || !pending_.empty(); });
                if (stopping_) return;
                client = pending_.front();
                pending_.pop_front();
                active_.insert(client.fd);
            }
            int served = 0;
            try { served = handle_(client.fd, client.served); } catch (...) {}
            std::lock_guard lock(mu_);
            active_.erase(client.fd);
            if (served && !stopping_) {
                try {
                    idle_.push_back({client.fd, served, Clock::now() + std::chrono::seconds(15)});
                    // Workers only append. The accept thread alone removes and
                    // closes idle descriptors, so poll never sees a recycled fd.
                    uint64_t one = 1;
                    while (::write(wake_, &one, sizeof one) < 0 && errno == EINTR) {}
                    continue;
                } catch (...) {}
            }
            ::close(client.fd);
        }
    }

public:
    HttpWorkerPool(size_t workers, size_t max_pending, Handle handle)
        : handle_(std::move(handle)), max_pending_(max_pending) {
        try {
            wake_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
            if (wake_ < 0) throw std::system_error(errno, std::generic_category(), "eventfd");
            threads_.reserve(workers);
            for (size_t i = 0; i < workers; ++i) threads_.emplace_back([this] { run(); });
        } catch (...) {
            stop();
            throw;
        }
    }
    HttpWorkerPool(const HttpWorkerPool&) = delete;
    HttpWorkerPool& operator=(const HttpWorkerPool&) = delete;
    ~HttpWorkerPool() { stop(); }

    // Ownership transfers to the pool on success only. Capacity is workers + max_pending connections in total, so a
    // descriptor that a free worker has not dequeued yet (thread not scheduled) does not count against the queue.
    bool enqueue(int fd, int served = 0) {
        {
            std::lock_guard lock(mu_);
            if (stopping_ || pending_.size() + active_.size() >= threads_.size() + max_pending_) return false;
            try { pending_.push_back({fd, served}); } catch (...) { return false; }
        }
        cv_.notify_one();
        return true;
    }

    static void reject(int fd) {
        constexpr char reply[] = "HTTP/1.1 429 Too Many Requests\r\nConnection: close\r\nContent-Length: 0\r\n\r\n";
        ::send(fd, reply, sizeof reply - 1, MSG_DONTWAIT | MSG_NOSIGNAL);
        ::close(fd);
    }

    bool poll_listener(int listener) {
        std::array<pollfd, idle_limit + 2> fds{};
        fds[0] = {listener, POLLIN, 0};
        fds[1] = {wake_, POLLIN, 0};
        size_t count = 2;
        {
            std::lock_guard lock(mu_);
            while (idle_.size() > idle_limit) {
                ::close(idle_.front().fd);
                idle_.pop_front();
            }
            for (auto& client : idle_) fds[count++] = {client.fd, POLLIN | POLLRDHUP, 0};
        }
        if (::poll(fds.data(), count, 200) < 0) {
            if (errno == EINTR) return false;
            throw std::system_error(errno, std::generic_category(), "poll");
        }
        if (fds[1].revents) {
            uint64_t value;
            while (::read(wake_, &value, sizeof value) < 0 && errno == EINTR) {}
        }
        const auto now = Clock::now();
        std::unique_lock lock(mu_);
        for (size_t i = count; i-- > 2;) {
            auto client = idle_[i-2];
            if (!fds[i].revents && client.expires > now) continue;
            idle_.erase(idle_.begin() + (i-2));
            // POLLIN also reports orderly EOF. Preserve half-closed sockets
            // that still have request bytes, without waking a worker for FIN.
            char byte;
            ssize_t ready = 0;
            if ((fds[i].revents & POLLIN) && client.expires > now) {
                do { ready = ::recv(client.fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT); }
                while (ready < 0 && errno == EINTR);
            }
            if (ready > 0) {
                lock.unlock();
                if (!enqueue(client.fd, client.served)) reject(client.fd);
                lock.lock();
            } else {
                ::close(client.fd);
            }
        }
        return fds[0].revents & POLLIN;
    }

    void stop() {
        {
            std::lock_guard lock(mu_);
            stopping_ = true;
            for (auto client : idle_) ::close(client.fd);
            idle_.clear();
            for (auto client : pending_) ::close(client.fd);
            pending_.clear();
            for (int fd : active_) ::shutdown(fd, SHUT_RDWR);
        }
        cv_.notify_all();
        for (auto& worker : threads_) if (worker.joinable()) worker.join();
        if (wake_ >= 0) ::close(wake_);
        wake_ = -1;
    }
};

} // namespace xe2
