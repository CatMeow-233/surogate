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

#include "surogate_fork/host_grad_overwrites.h"
#include "surogate_fork/omp_team.h"
#include "surogate_fork/switch_value.h"

namespace surogate_fork::cpu_step_pipeline {

bool parse_enabled(const char* value) {
    return switch_value::flag(kEnv, value);  // unset, "" or "0" off, "1" on, else throws (switch_values.py too)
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
    std::vector<std::size_t> order;  // default order (on-demand jobs left out, T137)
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

// T137: a deferred job waits in the default order until the on-demand jobs of its master ran (the rows job of a split
// embedding before its rest), unless it is demanded itself. Called with st.mu held.
bool held_back(const UpdatePipeline::State& st, std::size_t j) {
    if (!st.jobs[j].deferred) return false;
    auto it = st.by_master.find(st.jobs[j].master);
    if (it == st.by_master.end()) return false;
    for (std::size_t k : it->second)
        if (k != j && st.jobs[k].on_demand && st.done[k] != 1) return true;
    return false;
}

// The next job of the default order the worker may run now, or st.jobs.size(): done jobs are skipped for good,
// held-back ones only for now (T137; on-demand jobs are not in the order). Called with st.mu held.
std::size_t default_pick(UpdatePipeline::State& st) {
    while (st.next_default < st.order.size() && st.done[st.order[st.next_default]]) ++st.next_default;
    for (std::size_t i = st.next_default; i < st.order.size(); ++i) {
        const std::size_t j = st.order[i];
        if (!st.done[j] && !held_back(st, j)) return j;
    }
    return st.jobs.size();
}

// Pops demanded jobs that are already done; true when the worker has a job it may run now. Called with st.mu held.
bool has_work(UpdatePipeline::State& st) {
    while (!st.demand.empty() && st.done[st.demand.front()]) st.demand.pop_front();
    return !st.demand.empty() || default_pick(st) != st.jobs.size();
}

void worker_loop(std::shared_ptr<UpdatePipeline::State> sp) {
    UpdatePipeline::State& st = *sp;
    set_omp_serial_group(st.serial_group);
    std::unique_lock<std::mutex> lk(st.mu);
    for (;;) {
        st.cv.wait(lk, [&] { return st.stop || (st.remaining > 0 && has_work(st)); });
        if (st.remaining == 0 || !has_work(st)) {
            if (st.stop) return;
            continue;
        }
        std::size_t pick = st.jobs.size();
        if (!st.demand.empty()) {
            pick = st.demand.front();
            st.demand.pop_front();
            ++st.stats.demanded;
        } else {
            pick = default_pick(st);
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
            // A master is released once all of its jobs ran (one per master in step_cpu_streaming, two for a split
            // embedding, T137).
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

// Waits on `st` until the jobs writing `master` (or, with master == nullptr, all jobs) are done; with
// with_deferred == false the jobs marked deferred are not waited for (T137). On-demand jobs among them are demanded;
// for a master, every job it waits for is. st.mu not held.
void wait_on(UpdatePipeline::State& st, const void* master, bool with_deferred = true) {
    std::unique_lock<std::mutex> lk(st.mu);
    std::vector<std::size_t> want;
    if (master != nullptr) {
        auto it = st.by_master.find(master);
        if (it != st.by_master.end()) {
            for (std::size_t j : it->second)
                if (st.done[j] != 1 && (with_deferred || !st.jobs[j].deferred)) want.push_back(j);
        }
    } else if (!with_deferred || st.remaining > 0) {
        for (std::size_t j = 0; j < st.jobs.size(); ++j)
            if (st.done[j] != 1 && (with_deferred || !st.jobs[j].deferred)) want.push_back(j);
    }
    const auto ready = [&] {
        if (master == nullptr && with_deferred) return st.remaining == 0;
        return std::all_of(want.begin(), want.end(), [&](std::size_t j) { return st.done[j] == 1; });
    };
    if (!ready()) {
        for (std::size_t j : want)
            if (master != nullptr || st.jobs[j].on_demand) st.demand.push_back(j);
        st.cv.notify_all();
        const auto t0 = std::chrono::steady_clock::now();
        st.cv.wait(lk, ready);
        ++st.stats.waits;
        st.stats.wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    report(st);
}

std::vector<std::shared_ptr<UpdatePipeline::State>> pending_states() {
    Registry& r = registry();
    std::vector<std::shared_ptr<UpdatePipeline::State>> states;
    if (r.count.load(std::memory_order_acquire) == 0) return states;
    std::lock_guard<std::mutex> lk(r.mu);
    for (const auto& [master, st] : r.pending) {
        if (std::find(states.begin(), states.end(), st) == states.end()) states.push_back(st);
    }
    return states;
}

std::shared_ptr<UpdatePipeline::State> pending_state(const void* master) {
    Registry& r = registry();
    if (r.count.load(std::memory_order_acquire) == 0 || master == nullptr) return nullptr;
    std::lock_guard<std::mutex> lk(r.mu);
    auto it = r.pending.find(master);
    return it == r.pending.end() ? nullptr : it->second;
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
    const auto on_demand = [&](std::size_t i) { return st.jobs[i].on_demand; };
    st.order.erase(std::remove_if(st.order.begin(), st.order.end(), on_demand), st.order.end());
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

namespace {
// Ledger T138: the external owner's waits, or nullptr.
std::atomic<const ExternalWaits*> g_external{nullptr};
const ExternalWaits* external() {
    return g_external.load(std::memory_order_acquire);
}
}  // namespace

void set_external_waits(const ExternalWaits* waits) {
    g_external.store(waits, std::memory_order_release);
}

void wait_master(const void* master) {
    if (auto st = pending_state(master)) wait_on(*st, master);
    if (const ExternalWaits* x = external()) x->wait_master(master);  // T138
}

void wait_master_for_copy(const void* master, void* stream) {
    if (auto st = pending_state(master)) wait_on(*st, master);
    if (const ExternalWaits* x = external()) (void)x->wait_master_on(master, stream);  // T138: no host wait
}

void wait_master_but_deferred(const void* master) {
    if (auto st = pending_state(master)) wait_on(*st, master, /*with_deferred=*/false);
    if (const ExternalWaits* x = external()) x->wait_master(master);  // T138
}

bool is_pending(const void* master) {
    return pending_state(master) != nullptr;
}

void drain_all() {
    for (const auto& st : pending_states())
        wait_on(*st, nullptr);
    if (const ExternalWaits* x = external()) x->drain();  // T138
}

void drain_all_but_deferred() {
    for (const auto& st : pending_states())
        wait_on(*st, nullptr, /*with_deferred=*/false);
    if (const ExternalWaits* x = external()) x->drain();  // T138
}

void drain_for_micro_step(int micro_step) {
    // T13's upstream memset (SUROGATE_FORK_HOST_GRAD_MEMSET=1) zeroes every host gradient right after this call, the
    // one a deferred job still reads included.
    if (micro_step == 0 && !host_grad_memset_enabled()) {
        drain_all_but_deferred();
    } else {
        drain_all();
    }
}

std::size_t pending_masters() {
    return registry().count.load(std::memory_order_acquire);
}

}  // namespace surogate_fork::cpu_step_pipeline
