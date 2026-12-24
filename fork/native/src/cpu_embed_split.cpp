// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Fork ledger T137: the split embedding update (surogate_fork/cpu_embed_split.h has the design and why the result is
// the serial step's). Plain C++; the row gather is in cpu_embed_split.cu.
#include "surogate_fork/cpu_embed_split.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "surogate_fork/cpu_step_kernels.h"
#include "surogate_fork/omp_team.h"

namespace surogate_fork::cpu_embed_split {

bool parse_enabled(const char* value) {
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0) return false;
    if (std::strcmp(value, "1") == 0) return true;
    throw std::invalid_argument(std::string(kEnv) + "=" + value + ": expected 0 or 1");
}

bool enabled() {
    static const bool on = parse_enabled(std::getenv(kEnv));
    return on;
}

bool loops_qualify() {
    return cpu_adamw_simd_supported();
}

namespace {

struct Registry {
    std::mutex mu;
    std::unordered_set<const void*> declared;
    std::unordered_map<const void*, std::shared_ptr<Split>> splits;
};

Registry& registry() {
    static Registry* r = new Registry();  // never destroyed: the worker may outlive static destruction order
    return *r;
}

void unregister_split(const Split* split) {
    Registry& r = registry();
    std::lock_guard<std::mutex> lk(r.mu);
    auto it = r.splits.find(split->master());
    if (it != r.splits.end() && it->second.get() == split) r.splits.erase(it);
}

thread_local const ForwardIdsView* t_forward_ids = nullptr;

// Restores the calling thread's OpenMP serial group on scope exit (the rest job counts alone, see run_rest).
class SerialGroupScope {
public:
    explicit SerialGroupScope(const void* group)
        : mGroup(detail::omp_thread_serial_group()),
          mBeside(detail::omp_thread_beside()) {
        set_omp_serial_group(group);
    }
    ~SerialGroupScope() {
        detail::omp_thread_serial_group() = mGroup;
        detail::omp_thread_beside() = mBeside;
    }
    SerialGroupScope(const SerialGroupScope&) = delete;
    SerialGroupScope& operator=(const SerialGroupScope&) = delete;

private:
    const void* mGroup;
    bool mBeside;
};

}  // namespace

void declare(const void* master) {
    if (master == nullptr) return;
    Registry& r = registry();
    std::lock_guard<std::mutex> lk(r.mu);
    r.declared.insert(master);
}

void undeclare(const void* master) {
    if (master == nullptr) return;
    Registry& r = registry();
    std::lock_guard<std::mutex> lk(r.mu);
    r.declared.erase(master);
}

bool declared(const void* master) {
    Registry& r = registry();
    std::lock_guard<std::mutex> lk(r.mu);
    return r.declared.count(master) != 0;
}

bool any_declared() {
    Registry& r = registry();
    std::lock_guard<std::mutex> lk(r.mu);
    return !r.declared.empty();
}

std::string setup_note(bool pipeline_on) {
    if (!enabled() || pipeline_on) return {};
    return std::string("[surogate fork T137] ") + kEnv + "=1 does nothing: it splits T122's pipelined update, and " +
           cpu_step_pipeline::kEnv + " is not 1";
}

std::string no_split_note(bool eight_bit, bool loops, bool any_declared) {
    if (!loops) return {};
    const std::string head = std::string("[surogate fork T137] ") + kEnv + "=1 ";
    if (eight_bit) return head + "does nothing: the CPU AdamW state is 8-bit (T38), and only FP32 moments are split";
    if (!any_declared) {
        return head +
               "split nothing in the first step: no forward gathered an untied embedding row by row (a tied LM head, "
               "resident_nonblock, a sharded master or a captured forward)";
    }
    return head + "split nothing in the first step: no slot is a declared embedding table of two rows or more";
}

void say_once(const std::string& line) {
    if (line.empty()) return;
    static std::mutex mu;
    static std::unordered_set<std::string>* said = new std::unordered_set<std::string>();  // never destroyed
    {
        std::lock_guard<std::mutex> lk(mu);
        if (!said->insert(line).second) return;
    }
    std::fprintf(stderr, "%s\n", line.c_str());
}

void announce_setup(bool pipeline_on) {
    say_once(setup_note(pipeline_on));
}

Split::Split(const void* master, std::size_t rows, std::size_t width, RangeStep step)
    : mMaster(master),
      mRows(rows),
      mWidth(width),
      mStep(std::move(step)),
      mInS(rows, 0) {
    if (rows == 0 || width == 0 || !mStep) throw std::logic_error("cpu_embed_split: empty split");
}

bool Split::post(const std::int32_t* ids, std::size_t n) {
    std::lock_guard<std::mutex> lk(mMu);
    if (!mFixed) {
        for (std::size_t i = 0; i < n; ++i) {
            const std::int32_t id = ids[i];
            if (id >= 0 && static_cast<std::size_t>(id) < mRows) mInS[static_cast<std::size_t>(id)] = 1;
        }
        ++mStats.posts_accepted;
        return true;
    }
    for (std::size_t i = 0; i < n; ++i) {
        const std::int32_t id = ids[i];
        if (id >= 0 && static_cast<std::size_t>(id) < mRows && !mInS[static_cast<std::size_t>(id)]) {
            ++mStats.posts_refused;
            return false;
        }
    }
    ++mStats.posts_accepted;
    return true;
}

void Split::update_ranges(const std::vector<std::pair<std::size_t, std::size_t>>& ranges) {
    if (ranges.empty()) return;
    // Pieces of at most `cap` rows, so that each call stays below the size at which a loop takes a team and runs on
    // the thread that calls it.
    const std::size_t cap =
        mWidth < kOmpMinParallelElems ? std::max<std::size_t>(1, (kOmpMinParallelElems - 1) / mWidth) : 1;
    std::vector<std::pair<std::size_t, std::size_t>> pieces;
    std::size_t total = 0;
    for (const auto& [first, count] : ranges) {
        for (std::size_t r = first; r < first + count; r += cap) {
            pieces.emplace_back(r, std::min(cap, first + count - r));
        }
        total += count;
    }
    if (mWidth >= kOmpMinParallelElems) {
        for (const auto& [row, count] : pieces)
            mStep(row * mWidth, count * mWidth);  // each call takes its own team
        return;
    }
    const OmpTeam team(total * mWidth);
    const auto pieces_n = static_cast<long>(pieces.size());
#pragma omp parallel for schedule(dynamic, 16) num_threads(team.threads) if (team.threads > 1)
    for (long i = 0; i < pieces_n; ++i) {
        const auto& [row, count] = pieces[static_cast<std::size_t>(i)];
        mStep(row * mWidth, count * mWidth);
    }
}

void Split::run_rows() {
    std::vector<std::pair<std::size_t, std::size_t>> ranges;
    {
        std::lock_guard<std::mutex> lk(mMu);
        if (mRowsDone || mFixed) return;  // ran already (or is running inside run_rest on this thread)
        mFixed = true;
        for (std::size_t r = 0; r < mRows;) {
            if (!mInS[r]) {
                ++r;
                continue;
            }
            std::size_t e = r;
            while (e < mRows && mInS[e]) ++e;
            ranges.emplace_back(r, e - r);
            mStats.rows_first += e - r;
            r = e;
        }
    }
    update_ranges(ranges);
    std::lock_guard<std::mutex> lk(mMu);
    mRowsDone = true;
}

void Split::run_rest() {
    run_rows();
    std::vector<std::pair<std::size_t, std::size_t>> ranges;
    {
        std::lock_guard<std::mutex> lk(mMu);
        for (std::size_t r = 0; r < mRows;) {
            if (mInS[r]) {
                ++r;
                continue;
            }
            std::size_t e = r;
            while (e < mRows && !mInS[e]) ++e;
            ranges.emplace_back(r, e - r);
            mStats.rows_rest += e - r;
            r = e;
        }
    }
    {
        // This job may run during the next backward, beside the grad store's host functions (T123's norm partials),
        // which are in the worker's serial group: out of the group, each sees the other as a sharer (omp_team.h).
        const SerialGroupScope alone(nullptr);
        update_ranges(ranges);
    }
    unregister_split(this);
}

Split::Stats Split::stats() const {
    std::lock_guard<std::mutex> lk(mMu);
    return mStats;
}

std::vector<cpu_step_pipeline::Job> make_jobs(const std::shared_ptr<Split>& split, int rank) {
    {
        Registry& r = registry();
        std::lock_guard<std::mutex> lk(r.mu);
        r.splits[split->master()] = split;
    }
    std::vector<cpu_step_pipeline::Job> jobs(2);
    jobs[0].master = split->master();
    jobs[0].rank = rank;
    jobs[0].run = [split] { split->run_rows(); };
    jobs[0].on_demand = true;
    jobs[1].master = split->master();
    jobs[1].rank = 1 << 23;  // after every other job (consumption_rank tops out at 1 << 22)
    jobs[1].run = [split] { split->run_rest(); };
    jobs[1].deferred = true;
    return jobs;
}

bool post_ids(const void* master, const std::int32_t* ids, std::size_t n) {
    std::shared_ptr<Split> split = registered(master);
    return split && split->post(ids, n);
}

std::shared_ptr<Split> registered(const void* master) {
    Registry& r = registry();
    std::lock_guard<std::mutex> lk(r.mu);
    auto it = r.splits.find(master);
    return it == r.splits.end() ? nullptr : it->second;
}

const ForwardIdsView* current_forward_ids() {
    return t_forward_ids;
}

void set_forward_ids(const ForwardIdsView* ids) {
    t_forward_ids = ids;
}

}  // namespace surogate_fork::cpu_embed_split
