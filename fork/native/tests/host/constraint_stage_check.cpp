// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Host check of the fork's grammar-mask staging (ledger T43), built and run by
// fork/patches/tests/native/test_constraint_stage.py with the host compiler and the CUDA headers (no GPU, no libcudart).
//
// It compiles surogate_fork/constraint_fill.h and surogate_fork/constraint_stage.h as production includes them, with
// upstream's csrc/src/serve/core/host_worker_pool.cpp, and replaces the few CUDA runtime calls the stage makes with
// recording stubs: a copy is queued on the fake stream and performed only when the stream is drained (an event
// synchronize, or the end of a round), so a host write to the arena while a copy is still queued is caught. The
// "device" bitmask tensor is host memory.
//
// Against an emulation of upstream's update_constraint loop (accept, fill into a per-request host vector, one copy per
// row) over many rounds of random lane sets, it checks that the device bitmask rows and the sampling pointers are
// identical, counts the copies (one per run of consecutive lanes) and bytes, and checks consume(), exceptions, the
// switch parsing and that the pool really runs rows on several threads.
//
// Output: "PASS <name> <detail>" / "FAIL <name> <detail>" per check, "MEASURED <key> <value>", "DONE <passed>/<total>".

#include "surogate_fork/constraint_stage.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// ---------------------------------------------------------------------------------------------- CUDA stubs
namespace {
struct QueuedCopy {
    void* dst;
    const void* src;
    std::size_t bytes;
};
std::vector<QueuedCopy> g_queue;  // copies enqueued and not yet performed
std::uint64_t g_copies = 0, g_bytes = 0, g_event_syncs = 0, g_event_records = 0;
int g_fake_event = 0;

void drain() {
    for (const QueuedCopy& c : g_queue) {
        std::memcpy(c.dst, c.src, c.bytes);
    }
    g_queue.clear();
}
}  // namespace

extern "C" {
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t) {
    if (kind != cudaMemcpyHostToDevice) {
        return cudaErrorInvalidValue;
    }
    g_queue.push_back({dst, src, count});
    ++g_copies;
    g_bytes += count;
    return cudaSuccess;
}
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int) {
    *event = reinterpret_cast<cudaEvent_t>(&g_fake_event);
    return cudaSuccess;
}
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) {
    ++g_event_records;
    return cudaSuccess;
}
cudaError_t cudaEventSynchronize(cudaEvent_t) {
    ++g_event_syncs;
    drain();
    return cudaSuccess;
}
cudaError_t cudaEventDestroy(cudaEvent_t) {
    return cudaSuccess;
}
}

namespace sinfer {
void cuda_check(cudaError_t err, const char* expr, const char*, int) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA stub error in ") + expr);
    }
}
PinnedHostBuffer::PinnedHostBuffer(std::size_t size_bytes)
    : data_(::operator new(size_bytes)),
      size_(size_bytes) {
    std::memset(data_, 0x5A, size_bytes);
}
PinnedHostBuffer::~PinnedHostBuffer() {
    ::operator delete(data_);
}
void* PinnedHostBuffer::data() const noexcept {
    return data_;
}
std::size_t PinnedHostBuffer::size() const noexcept {
    return size_;
}
}  // namespace sinfer

// ---------------------------------------------------------------------------------------------- model of a grammar
namespace {
using surogate_fork::constraint::ConstraintMaskStage;
using surogate_fork::constraint::lane_runs;
using surogate_fork::constraint::LaneRun;
using surogate_fork::constraint::parse_fill_threads;
using surogate_fork::constraint::RowFillPool;

// A deterministic stateful matcher: the mask depends on every accepted token, as a grammar's does.
struct FakeGrammar {
    std::uint64_t state;
    void accept(int token) {
        state = (state ^ static_cast<std::uint64_t>(token + 1)) * 0x100000001B3ull;
    }
    void fill(std::span<std::int32_t> mask) const {
        std::uint64_t x = state;
        for (auto& word : mask) {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            word = static_cast<std::int32_t>(static_cast<std::uint32_t>((x * 0x2545F4914F6CDD1Dull) >> 32));
        }
        if (in_bad_state()) {
            throw std::invalid_argument("no continuation " + std::to_string(state % 1000));
        }
    }
    bool in_bad_state() const {
        return poison && state % 7 == 0;
    }
    bool poison = false;
};

struct Request {  // the parts of ProgramImplCore's RequestControl and SequenceState that update_constraint reads
    std::unique_ptr<FakeGrammar> constraint;
    std::size_t frontier = 0;
    std::vector<int> ledger;
    std::uint32_t lane = 0;
    std::vector<std::int32_t> host_mask;    // upstream's token_bitmask_host
    const std::int32_t* bitmask = nullptr;  // upstream's sampling_host.token_bitmask
};

int g_pass = 0, g_total = 0;
void report(bool ok, const char* name, const std::string& detail) {
    ++g_total;
    g_pass += ok;
    std::printf("%s %s %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
}

// upstream's ProgramImplCore::update_constraint, with the fork's consume() first (ledger T43)
void update_constraint(Request& r, std::vector<std::int32_t>& device, std::size_t words, ConstraintMaskStage* stage) {
    if (!r.constraint) {
        return;
    }
    if (const std::int32_t* staged = stage ? stage->consume(r.lane, r.constraint.get(), r.ledger.size()) : nullptr) {
        r.bitmask = staged;
        return;
    }
    while (r.frontier < r.ledger.size()) {
        r.constraint->accept(r.ledger[r.frontier++]);
    }
    r.host_mask.resize(words);
    r.constraint->fill(r.host_mask);
    std::int32_t* row = device.data() + static_cast<std::size_t>(r.lane) * words;
    // upstream's pageable cudaMemcpyAsync: the stub queues it, the source vector stays alive until drained
    cudaMemcpyAsync(row, r.host_mask.data(), words * sizeof(std::int32_t), cudaMemcpyHostToDevice, nullptr);
    r.bitmask = row;
}

void stage_rows(ConstraintMaskStage& stage,
                std::vector<Request>& requests,
                const std::vector<std::uint32_t>& lanes,
                std::vector<std::int32_t>& device,
                std::size_t words) {
    stage.stage(
        lanes.size(),
        [&](std::size_t row) -> std::int64_t {
            return requests[lanes[row]].constraint ? std::int64_t{requests[lanes[row]].lane} : -1;
        },
        [&](std::size_t row) -> const void* { return requests[lanes[row]].constraint.get(); },
        [&](std::size_t row) { return requests[lanes[row]].ledger.size(); },
        [&](std::size_t row, std::span<std::int32_t> mask) {
            if (!g_queue.empty()) {
                throw std::logic_error("arena written while a copy is queued");
            }
            Request& r = requests[lanes[row]];
            while (r.frontier < r.ledger.size()) {
                r.constraint->accept(r.ledger[r.frontier++]);
            }
            r.constraint->fill(mask);
        },
        device.data(),
        nullptr);
    (void)words;
}
}  // namespace

static int run_checks();

int main() {
    try {
        return run_checks();
    } catch (const std::exception& e) {
        std::printf("FAIL uncaught_exception %s\nDONE %d/%d\n", e.what(), g_pass, g_total + 1);
        return 1;
    }
}

static int run_checks() {
    // 1. Switch parsing.
    {
        bool ok = parse_fill_threads(nullptr) == 0 && parse_fill_threads("") == 0 && parse_fill_threads("0") == 0 &&
                  parse_fill_threads("1") == 1 && parse_fill_threads("4") == 4 && parse_fill_threads("64") == 64;
        for (const char* bad : {"65", "-1", "two", "4 ", "1e2", "99999999999999999999"}) {
            try {
                parse_fill_threads(bad);
                ok = false;
            } catch (const std::invalid_argument&) {
            }
        }
        report(ok, "switch_parses_0_to_64_and_refuses_the_rest", "");
    }

    // 2. lane_runs.
    {
        const auto runs = lane_runs({7, 3, 4, 5, 9, 10, 0, 4});
        const bool ok = runs.size() == 4 && runs[0].first == 0 && runs[0].count == 1 && runs[1].first == 3 &&
                        runs[1].count == 3 && runs[2].first == 7 && runs[2].count == 1 && runs[3].first == 9 &&
                        runs[3].count == 2 && lane_runs({}).empty();
        report(ok, "lane_runs_groups_consecutive_lanes_only", "");
    }

    // 3. RowFillPool: every row once, several threads, lowest row's exception after all rows ran.
    {
        RowFillPool pool(4);
        std::vector<std::atomic<int>> seen(257);
        std::mutex m;
        std::set<std::thread::id> ids;
        pool.for_each(seen.size(), [&](std::size_t i) {
            seen[i].fetch_add(1);
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            std::lock_guard lock(m);
            ids.insert(std::this_thread::get_id());
        });
        bool once = std::all_of(seen.begin(), seen.end(), [](const std::atomic<int>& v) { return v.load() == 1; });
        report(once, "pool_runs_every_row_exactly_once", "");
        report(ids.size() >= 2, "pool_uses_more_than_one_thread", "threads_seen=" + std::to_string(ids.size()));
        std::vector<std::atomic<int>> ran(100);
        std::string what;
        try {
            pool.for_each(ran.size(), [&](std::size_t i) {
                ran[i].fetch_add(1);
                if (i == 61 || i == 17 || i == 90) {
                    throw std::runtime_error("row " + std::to_string(i));
                }
            });
        } catch (const std::runtime_error& e) {
            what = e.what();
        }
        once = std::all_of(ran.begin(), ran.end(), [](const std::atomic<int>& v) { return v.load() == 1; });
        report(what == "row 17" && once, "pool_rethrows_the_lowest_row_after_all_rows_ran", "caught='" + what + "'");
        RowFillPool single(1);
        std::thread::id caller = std::this_thread::get_id(), other;
        bool all_caller = true;
        single.for_each(10, [&](std::size_t) {
            if (std::this_thread::get_id() != caller) {
                all_caller = false;
            }
        });
        report(all_caller, "one_thread_runs_on_the_caller", "");
        (void)other;
    }

    // 4. Rounds: fork stage + consume against upstream's loop, bit for bit, with copy counts.
    {
        const std::uint32_t lanes_total = 64;
        const std::size_t words = 4748;  // (151936 + 31) / 32
        std::mt19937 rng(7);
        std::vector<Request> up(lanes_total), fk(lanes_total);
        for (std::uint32_t l = 0; l < lanes_total; ++l) {
            up[l].lane = fk[l].lane = l;
            if (rng() % 4 != 0) {  // three lanes in four are constrained
                const std::uint64_t seed = rng();
                up[l].constraint = std::make_unique<FakeGrammar>(FakeGrammar{seed});
                fk[l].constraint = std::make_unique<FakeGrammar>(FakeGrammar{seed});
            }
            for (int t = 0; t < 5; ++t) {
                const int tok = static_cast<int>(rng() % 151936);
                up[l].ledger.push_back(tok);
                fk[l].ledger.push_back(tok);
            }
        }
        std::vector<std::int32_t> dev_up(lanes_total * words, -1), dev_fk(lanes_total * words, -1);
        ConstraintMaskStage stage(4, lanes_total, words);
        std::uint64_t up_copies = 0, fk_copies = 0, fk_bytes = 0, runs_expected = 0, rows_constrained = 0;
        bool identical = true, pointers = true, untouched = true;
        for (int round = 0; round < 200; ++round) {
            std::vector<std::uint32_t> lanes;  // a random batch of distinct lanes in random order
            for (std::uint32_t l = 0; l < lanes_total; ++l) {
                if (rng() % 3 != 0) {
                    lanes.push_back(l);
                }
            }
            std::shuffle(lanes.begin(), lanes.end(), rng);
            if (round % 50 == 0) {
                lanes.clear();
            }  // an empty round
            // upstream
            std::uint64_t before = g_copies;
            for (std::uint32_t l : lanes) {
                update_constraint(up[l], dev_up, words, nullptr);
            }
            drain();
            up_copies += g_copies - before;
            // fork: stage, then the per-row loop's update_constraint
            std::vector<std::int32_t> snapshot = dev_fk;
            before = g_copies;
            const std::uint64_t bytes_before = g_bytes;
            stage_rows(stage, fk, lanes, dev_fk, words);
            std::vector<std::uint32_t> constrained;
            for (std::uint32_t l : lanes) {
                if (fk[l].constraint) {
                    constrained.push_back(l);
                }
            }
            for (std::uint32_t l : lanes) {
                update_constraint(fk[l], dev_fk, words, &stage);
            }
            fk_copies += g_copies - before;
            fk_bytes += g_bytes - bytes_before;
            runs_expected += lane_runs(constrained).size();
            rows_constrained += constrained.size();
            drain();
            for (std::uint32_t l : lanes) {
                if (!up[l].constraint) {
                    continue;
                }
                identical = identical && std::equal(dev_up.begin() + l * words,
                                                    dev_up.begin() + (l + 1) * words,
                                                    dev_fk.begin() + l * words);
                pointers = pointers && (up[l].bitmask - dev_up.data()) == (fk[l].bitmask - dev_fk.data());
            }
            for (std::uint32_t l = 0; l < lanes_total; ++l) {  // rows this round did not fill keep their bytes
                if (std::find(constrained.begin(), constrained.end(), l) != constrained.end()) {
                    continue;
                }
                untouched = untouched && std::equal(snapshot.begin() + l * words,
                                                    snapshot.begin() + (l + 1) * words,
                                                    dev_fk.begin() + l * words);
            }
            for (std::uint32_t l : lanes) {  // the next round's token
                const int tok = static_cast<int>(rng() % 151936);
                up[l].ledger.push_back(tok);
                fk[l].ledger.push_back(tok);
            }
        }
        report(identical, "device_bitmask_rows_bit_identical_to_upstream", "rounds=200");
        report(pointers, "sampling_pointers_equal_upstream", "");
        report(untouched, "rows_not_filled_this_round_keep_their_bytes", "");
        report(fk_copies == runs_expected && fk_bytes == rows_constrained * words * sizeof(std::int32_t),
               "one_copy_per_run_of_consecutive_lanes",
               "copies=" + std::to_string(fk_copies) + " runs=" + std::to_string(runs_expected) +
                   " bytes=" + std::to_string(fk_bytes));
        report(up_copies == rows_constrained,
               "upstream_copies_one_per_constrained_row",
               "copies=" + std::to_string(up_copies) + " rows=" + std::to_string(rows_constrained));
        report(g_event_syncs > 0,
               "stage_waits_for_the_previous_upload_before_refilling_the_arena",
               "event_syncs=" + std::to_string(g_event_syncs));
        std::printf("MEASURED rounds 200 constrained_rows %llu upstream_copies %llu fork_copies %llu\n",
                    static_cast<unsigned long long>(rows_constrained),
                    static_cast<unsigned long long>(up_copies),
                    static_cast<unsigned long long>(fk_copies));
    }

    // 5. consume(): only an exact (state, ledger) match, once; stage() forgets old entries.
    {
        const std::size_t words = 8;
        std::vector<std::int32_t> device(4 * words, 0);
        ConstraintMaskStage stage(2, 4, words);
        std::vector<Request> reqs(4);
        for (std::uint32_t l = 0; l < 4; ++l) {
            reqs[l].lane = l;
            reqs[l].constraint = std::make_unique<FakeGrammar>(FakeGrammar{l + 1});
            reqs[l].ledger = {1, 2, 3};
        }
        stage_rows(stage, reqs, {0, 1, 2}, device, words);
        bool ok = stage.consume(0, reqs[0].constraint.get(), 3) == device.data();
        ok = ok && stage.consume(0, reqs[0].constraint.get(), 3) == nullptr;   // only once
        ok = ok && stage.consume(1, reqs[1].constraint.get(), 4) == nullptr;   // other ledger length
        ok = ok && stage.consume(1, reqs[1].constraint.get(), 3) == nullptr;   // the miss forgot it
        ok = ok && stage.consume(2, reqs[0].constraint.get(), 3) == nullptr;   // other grammar state
        ok = ok && stage.consume(3, reqs[3].constraint.get(), 3) == nullptr;   // never staged
        ok = ok && stage.consume(99, reqs[3].constraint.get(), 3) == nullptr;  // outside the tensor
        stage_rows(stage, reqs, {0, 1, 2}, device, words);
        stage_rows(stage, reqs, {3}, device, words);
        ok = ok && stage.consume(0, reqs[0].constraint.get(), 3) == nullptr;  // forgotten by the next stage
        ok = ok && stage.consume(3, reqs[3].constraint.get(), 3) == device.data() + 3 * words;
        drain();
        report(ok, "consume_matches_state_and_ledger_once", "");
    }

    // 6. A failing row: the lowest failing row's exception, no copy, nothing staged.
    {
        const std::size_t words = 16;
        std::vector<std::int32_t> device(8 * words, 0);
        ConstraintMaskStage stage(3, 8, words);
        std::vector<Request> reqs(8);
        for (std::uint32_t l = 0; l < 8; ++l) {
            reqs[l].lane = l;
            reqs[l].constraint = std::make_unique<FakeGrammar>(FakeGrammar{l == 5 || l == 2 ? 7u : 100u + l});
            reqs[l].constraint->poison = true;
        }
        const std::uint64_t before = g_copies;
        std::string what;
        try {
            stage_rows(stage, reqs, {6, 5, 3, 2, 1}, device, words);  // rows 1 (lane 5) and 3 (lane 2) fail
        } catch (const std::invalid_argument& e) {
            what = e.what();
        }
        bool ok = !what.empty() && g_copies == before;
        for (std::uint32_t l = 0; l < 8; ++l) {
            ok = ok && stage.consume(l, reqs[l].constraint.get(), 0) == nullptr;
        }
        report(ok, "failing_row_throws_and_uploads_nothing", "caught='" + what + "'");
    }

    std::printf("DONE %d/%d\n", g_pass, g_total);
    return g_pass == g_total ? 0 : 1;
}
