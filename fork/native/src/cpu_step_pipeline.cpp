// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Fork ledger T122: the worker and the registry of the layer-pipelined CPU update (surogate_fork/cpu_step_pipeline.h
// has the design and why the result is the serial step's).
#include "surogate_fork/cpu_step_pipeline.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

#include "surogate_fork/omp_team.h"

namespace surogate_fork::cpu_step_pipeline {

bool parse_enabled(const char* value) {
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0) return false;
    if (std::strcmp(value, "1") == 0) return true;
    throw std::invalid_argument(std::string(kEnv) + "=" + value + ": expected 0 or 1");
}

bool enabled() {
    static const bool on = parse_enabled(std::getenv(kEnv));
    return on;
}

int consumption_rank(std::string_view name) {
    if (name.find("embed") != std::string_view::npos) return 0;
    constexpr std::string_view kBlocks = "blocks[";
    if (name.rfind(kBlocks, 0) == 0) {
        long layer = 0;
        std::size_t i = kBlocks.size();
        bool digits = false;
        while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
            layer = layer * 10 + (name[i] - '0');
            if (layer > (1 << 20)) break;
            digits = true;
            ++i;
        }
        if (digits && i < name.size() && name[i] == ']') return 1 + static_cast<int>(layer);
    }
    return 1 << 22;
}

struct UpdatePipeline::State {
    const void* serial_group = nullptr;
    mutable std::mutex mu;
    std::condition_variable cv;
    std::vector<Job> jobs;
    std::vector<char> done;
    std::vector<std::size_t> order;  // default order
    std::size_t next_default = 0;
    std::deque<std::size_t> demand;
    std::unordered_map<const void*, std::vector<std::size_t>> by_master;
    std::size_t remaining = 0;
    std::exception_ptr error;
    bool stop = false;
    Stats stats;
};

namespace {

struct Registry {
    std::mutex mu;
    std::unordered_map<const void*, std::shared_ptr<UpdatePipeline::State>> pending;
    std::atomic<std::size_t> count{0};
};

Registry& registry() {
    static Registry* r = new Registry();  // never destroyed: workers may outlive static destruction order
    return *r;
}

void unregister(const void* master) {
    Registry& r = registry();
    std::lock_guard<std::mutex> lk(r.mu);
    if (r.pending.erase(master) != 0) r.count.fetch_sub(1, std::memory_order_release);
}

// Rethrows a pending error once, and only then releases the masters of the dropped jobs, so that the first wait on
// any of them, or a drain, reports it. Called with st.mu held.
void report(UpdatePipeline::State& st) {
    if (st.error) {
        std::exception_ptr e = st.error;
        st.error = nullptr;
        for (const auto& [master, idx] : st.by_master)
            unregister(master);
        std::rethrow_exception(e);
    }
}

void worker_loop(std::shared_ptr<UpdatePipeline::State> sp) {
    UpdatePipeline::State& st = *sp;
    set_omp_serial_group(st.serial_group);
    std::unique_lock<std::mutex> lk(st.mu);
    for (;;) {
        st.cv.wait(lk, [&] { return st.stop || st.remaining > 0; });
        if (st.remaining == 0) {
            if (st.stop) return;
            continue;
        }
        std::size_t pick = st.jobs.size();
        while (!st.demand.empty()) {
            const std::size_t d = st.demand.front();
            st.demand.pop_front();
            if (!st.done[d]) {
                pick = d;
                ++st.stats.demanded;
                break;
            }
        }
        if (pick == st.jobs.size()) {
            while (st.next_default < st.order.size() && st.done[st.order[st.next_default]])
                ++st.next_default;
            pick = st.order[st.next_default];
        }
        st.done[pick] = 2;  // running: not picked again
        lk.unlock();
        std::exception_ptr err;
        try {
            st.jobs[pick].run();
        } catch (...) {
            err = std::current_exception();
        }
        lk.lock();
        if (err) {
            // Stop at the first failure: every job not yet run is dropped (see the header for what that means); their
            // masters stay registered until report() has rethrown the error.
            st.error = err;
            for (std::size_t i = 0; i < st.jobs.size(); ++i)
                st.done[i] = 1;
            st.remaining = 0;
        } else {
            st.done[pick] = 1;
            --st.remaining;
            // A master is released once all of its jobs ran (one per master in step_cpu_streaming).
            bool all = true;
            for (std::size_t j : st.by_master[st.jobs[pick].master])
                all = all && st.done[j] == 1;
            if (all) unregister(st.jobs[pick].master);
        }
        if (st.remaining == 0) {
            st.demand.clear();
            for (auto& job : st.jobs)
                job.run = nullptr;  // drop captured tensors and closures
        }
        st.cv.notify_all();
    }
}

// Waits on `st` until the jobs writing `master` (or, with master == nullptr, all jobs) are done. st.mu not held.
void wait_on(UpdatePipeline::State& st, const void* master) {
    std::unique_lock<std::mutex> lk(st.mu);
    std::vector<std::size_t> want;
    if (master != nullptr) {
        auto it = st.by_master.find(master);
        if (it != st.by_master.end()) {
            for (std::size_t j : it->second)
                if (st.done[j] != 1) want.push_back(j);
        }
    }
    const auto ready = [&] {
        if (master == nullptr) return st.remaining == 0;
        return std::all_of(want.begin(), want.end(), [&](std::size_t j) { return st.done[j] == 1; });
    };
    if (!ready()) {
        for (std::size_t j : want)
            st.demand.push_back(j);
        st.cv.notify_all();
        const auto t0 = std::chrono::steady_clock::now();
        st.cv.wait(lk, ready);
        ++st.stats.waits;
        st.stats.wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    report(st);
}

}  // namespace

UpdatePipeline::UpdatePipeline(const void* serial_group)
    : mState(std::make_shared<State>()) {
    mState->serial_group = serial_group;
    mThread = std::thread(worker_loop, mState);
}

UpdatePipeline::~UpdatePipeline() {
    drain_noexcept();
    {
        std::lock_guard<std::mutex> lk(mState->mu);
        mState->stop = true;
    }
    mState->cv.notify_all();
    if (mThread.joinable()) mThread.join();
}

void UpdatePipeline::start(std::vector<Job> jobs) {
    drain();
    State& st = *mState;
    std::lock_guard<std::mutex> lk(st.mu);
    st.jobs = std::move(jobs);
    st.done.assign(st.jobs.size(), 0);
    st.order.resize(st.jobs.size());
    std::iota(st.order.begin(), st.order.end(), std::size_t{0});
    std::stable_sort(st.order.begin(), st.order.end(), [&](std::size_t a, std::size_t b) {
        return st.jobs[a].rank < st.jobs[b].rank;
    });
    st.next_default = 0;
    st.demand.clear();
    st.by_master.clear();
    for (std::size_t i = 0; i < st.jobs.size(); ++i)
        st.by_master[st.jobs[i].master].push_back(i);
    {
        Registry& r = registry();
        std::lock_guard<std::mutex> rl(r.mu);
        for (const auto& [master, idx] : st.by_master) {
            if (r.pending.count(master) != 0) {
                throw std::logic_error("cpu_step_pipeline: a master is already pending in another pipeline");
            }
        }
        for (const auto& [master, idx] : st.by_master) {
            r.pending.emplace(master, mState);
            r.count.fetch_add(1, std::memory_order_release);
        }
    }
    st.stats.jobs = st.jobs.size();
    st.stats.demanded = 0;
    ++st.stats.starts;
    st.remaining = st.jobs.size();
    st.cv.notify_all();
}

void UpdatePipeline::drain() {
    wait_on(*mState, nullptr);
}

void UpdatePipeline::drain_noexcept() noexcept {
    try {
        drain();
    } catch (...) {
    }
}

bool UpdatePipeline::busy() const {
    std::lock_guard<std::mutex> lk(mState->mu);
    return mState->remaining > 0;
}

UpdatePipeline::Stats UpdatePipeline::stats() const {
    std::lock_guard<std::mutex> lk(mState->mu);
    return mState->stats;
}

void wait_master(const void* master) {
    Registry& r = registry();
    if (r.count.load(std::memory_order_acquire) == 0 || master == nullptr) return;
    std::shared_ptr<UpdatePipeline::State> st;
    {
        std::lock_guard<std::mutex> lk(r.mu);
        auto it = r.pending.find(master);
        if (it == r.pending.end()) return;
        st = it->second;
    }
    wait_on(*st, master);
}

void drain_all() {
    Registry& r = registry();
    if (r.count.load(std::memory_order_acquire) == 0) return;
    std::vector<std::shared_ptr<UpdatePipeline::State>> states;
    {
        std::lock_guard<std::mutex> lk(r.mu);
        for (const auto& [master, st] : r.pending) {
            if (std::find(states.begin(), states.end(), st) == states.end()) states.push_back(st);
        }
    }
    for (const auto& st : states)
        wait_on(*st, nullptr);
}

std::size_t pending_masters() {
    return registry().count.load(std::memory_order_acquire);
}

}  // namespace surogate_fork::cpu_step_pipeline
