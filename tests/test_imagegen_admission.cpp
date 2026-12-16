// SPDX-License-Identifier: Apache-2.0
#include "imagegen/admission.hpp"
#include <cassert>
#include <deque>
#include <map>
#include <memory>
#include <string>

struct Job { int id; };
struct Queue : std::deque<std::unique_ptr<Job>> {
    int fail = -1;
    void push_back(value_type job) {
        if (job->id == fail) throw std::bad_alloc();
        std::deque<value_type>::push_back(std::move(job));
    }
};

int main() {
    Queue pending;
    std::map<int, std::string> jobs;
    auto submit = [&](int start, int count, bool fail_reply = false) {
        xe2::imagegen::Admission transaction(pending, jobs);
        for (int i = start; i < start+count; ++i)
            transaction.append(std::make_unique<Job>(i), "queued");
        if (fail_reply) throw std::bad_alloc();
        transaction.commit();
    };
    submit(0, 1);
    for (int fail = 1; fail <= 16; ++fail) {
        pending.fail = fail;
        try { submit(1, 15, fail == 16); assert(false); }
        catch (const std::bad_alloc&) {}
        assert(pending.size() == 1 && pending.front()->id == 0);
        assert(jobs.size() == 1 && jobs.contains(0));
    }
    submit(1, 15);
    assert(pending.size() == 16 && jobs.size() == 16);
}
