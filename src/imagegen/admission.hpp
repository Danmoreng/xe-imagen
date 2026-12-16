// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdexcept>
#include <utility>

namespace xe2::imagegen {
// Hold the engine lock through commit. If building a row or serializing the
// acknowledgement fails, discard only the appended suffix and its metadata.
template<class Pending, class Jobs>
class Admission {
    Pending& pending;
    Jobs& jobs;
    const size_t initial;
    bool committed = false;
public:
    Admission(Pending& p, Jobs& j) : pending(p), jobs(j), initial(p.size()) {}
    Admission(const Admission&) = delete;
    ~Admission() {
        while (!committed && pending.size() > initial) {
            jobs.erase(pending.back()->id);
            pending.pop_back();
        }
    }
    void append(typename Pending::value_type job, typename Jobs::mapped_type row) {
        auto [it, inserted] = jobs.emplace(job->id, std::move(row));
        if (!inserted) throw std::runtime_error("Duplicate job ID");
        try { pending.push_back(std::move(job)); }
        catch (...) { jobs.erase(it); throw; }
    }
    void commit() noexcept { committed = true; }
};
} // namespace xe2::imagegen
