// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Fork-owned (ledger T122). cpu_training: the CPU AdamW update of one optimizer step runs tensor by tensor on a worker
// thread while the rank thread already enqueues the next forward; each read of a master waits only for that master
// (python-rl R27, train-native #22, with exact clipping and bit for bit the serial result).
//
// Upstream (282f9901): AdamW8BitOptimizer::step_cpu_streaming runs on the rank thread after the backward: the global
// gradient norm over every host gradient, then one AdamW call per master (cpu_adamw.cpp; T15 vectorizes it, T38 swaps
// the moments for the 8-bit state), then invalidate() and sync_work_from_master(); only then does the binding return
// and the next forward start. The card waits for all of it (Qwen3-8B, BF16 master, FP32 moments: 22 B/param x 8.19B
// = 180 GB of host DRAM traffic, about 2.6-3 s at 60-70 GB/s; fork/docs/performance.md "cpu_training 主机端步").
//
// What may start before the global norm is known: nothing of the update. Every element's update reads
// grad_scale = token_scale x clip_scale, and clip_scale is min(1, grad_clip / (norm x token_scale)). Only the per-tensor
// squared norms the global norm is summed from can be taken earlier (T123, surogate_fork/cpu_norm_partials.h). So the
// step still computes the norm, the clip factor and grad_scale on the rank thread first, exactly as upstream; then:
//
//   1. It resolves every slot in slot order on the rank thread, with the calls upstream's loop makes (get_master,
//      get_cpu_grad, the slot size check, the kernel choice for the dtypes and codec), and keeps what to run for each.
//      If resolving slot k throws, slots 0..k-1 are updated on the rank thread and the exception is rethrown: the
//      state and the throw point are upstream's, whose loop updates 0..k-1 and throws at k.
//   2. Otherwise it hands the prepared calls to UpdatePipeline (one job per master; a tied lm_head is the embedding's
//      master, T10, and has one slot) and returns after invalidate(), sync_work_from_master() and the OptimizerDone
//      record, as upstream does after its loop.
//   3. The worker runs the jobs one at a time, each with the arguments upstream's loop would pass. A job that a reader
//      is waiting for runs next; otherwise the default order is the next forward's: embedding, blocks[0], blocks[1],
//      ..., then the rest (the slots themselves are in DslParamStore's sorted name order: blocks[0], blocks[10], ...).
//   4. Every read or write of a master outside the jobs goes through DslWeightManager, which calls wait_master() first:
//      gather_block and gather_non_block before each conversion, get_master, synchronize_master, gather_full_master,
//      sync_work_from_master, iterate_tensors (checkpoint save and load, export), and get() whenever it hands out the
//      master itself (cpu_training's Gemma4 PLI embedding has no work copy: the embedding kernel reads the mapped
//      pinned master, and the PLI table is never gathered). The CPU AdamW moments are only read by
//      T21's checkpoint containers, which call drain_all() first; the host gradients are next written by micro-step 0
//      of the next backward, whose start_micro_step() calls drain_all() first (with ledger T137, drain_for_micro_step:
//      a deferred embedding remainder keeps running until offload_non_block_grads).
//
// Why the result is bit-identical to the serial order: each job is one upstream AdamW call over its own master, its
// own moments (disjoint offsets of the layout, T21) and a gradient nobody writes until drain_all(); the loops compute
// every element with one thread from its own inputs, so neither the job order nor the team size changes a bit (T5,
// T15, T38). The worker's writes happen before wait_master() returns (mutex release/acquire), and the reader's
// conversion is enqueued after that return, so its H2D copies read the updated bytes. The moments, the masters, the
// norm and the checkpoint files are the serial step's. Evaluation, a stop, a checkpoint between steps, export and
// resume read through the same waits. An exception on the rank thread while the worker runs (an OOM in the next
// forward, a KeyboardInterrupt) leaves the worker running to the end; everything that reads the state afterwards
// waits, so it sees the completed update, as after a serial step. The one difference: an exception thrown inside a
// job (the AdamW loops have no throwing operation, and step 1 already raised every check that can throw) would stop
// the worker; the jobs that had run are not upstream's slot prefix, so then the masters are not upstream's either. It
// is rethrown once, at the next wait or drain on a rank thread.
//
// SUROGATE_FORK_CPU_STEP_PIPELINE (read once per process): unset or "0" upstream's serial step (the default: the
// result is the same, but the worker's DRAM traffic and team now overlap the forward's gathers and kernel launches,
// which can cost time; measured nowhere yet); "1" pipelined on one GPU (world size 1, not capturing); anything else is
// refused with std::invalid_argument naming the variable.
//
// This header and fork/native/src/cpu_step_pipeline.cpp are plain C++ (no CUDA);
// fork/patches/tests/native/test_cpu_step_overlap.py builds them into fork/native/tests/host/cpu_step_overlap_check.cpp
// with upstream's cpu_adamw.cpp and checks the pipelined step against a copy of upstream's loop. That the weight
// manager's readers wait is pinned in the same Python test, not run (the weight manager needs CUDA).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace surogate_fork::cpu_step_pipeline {

inline constexpr const char* kEnv = "SUROGATE_FORK_CPU_STEP_PIPELINE";

// "0", empty or nullptr: false; "1": true; anything else throws std::invalid_argument naming kEnv.
bool parse_enabled(const char* value);
// The switch, read once per process.
bool enabled();

// The default position of a master in the next forward: names containing "embed" first, then blocks[N] by N, then
// the rest; ties keep slot order.
int consumption_rank(std::string_view name);

struct Job {
    const void* master = nullptr;  // the storage the job writes; readers wait on this pointer
    int rank = 0;                  // default order (lower first)
    std::function<void()> run;     // one slot's update, prepared on the rank thread
    // Ledger T137 (surogate_fork/cpu_embed_split.h): a job outside the default order, run only once a reader or a
    // drain waits for it; and a job that drain_all_but_deferred() and wait_master_but_deferred() do not wait for,
    // which the default order holds back while an on-demand job of the same master is pending.
    bool on_demand = false;
    bool deferred = false;
};

class UpdatePipeline {
public:
    // Starts the worker thread from the calling (rank) thread, so it inherits its CPU affinity; the worker's OpenMP
    // regions join `serial_group` (omp_team.h), the group of the rank thread and its host functions, whose regions
    // never overlap the worker's (the next backward starts only after drain_all()).
    explicit UpdatePipeline(const void* serial_group);
    ~UpdatePipeline();  // waits for the jobs (an error is dropped), stops and joins the worker

    UpdatePipeline(const UpdatePipeline&) = delete;
    UpdatePipeline& operator=(const UpdatePipeline&) = delete;

    // Waits for any previous jobs (rethrowing their error), registers each job's master and wakes the worker.
    // Throws std::logic_error if a master is already pending in another pipeline.
    void start(std::vector<Job> jobs);
    // Waits until every job finished; rethrows a job's exception once (the first wait or drain that sees it).
    void drain();
    void drain_noexcept() noexcept;
    [[nodiscard]] bool busy() const;

    struct Stats {
        std::size_t jobs = 0;      // last start()
        std::size_t demanded = 0;  // jobs a reader was waiting for when the worker picked them
        std::size_t waits = 0;     // wait_master() calls that blocked
        double wait_s = 0.0;       // time those calls blocked
        std::uint64_t starts = 0;  // start() calls since construction
    };
    [[nodiscard]] Stats stats() const;

    struct State;  // shared with the registry and the worker

private:
    std::shared_ptr<State> mState;
    std::thread mThread;
};

// Called before a master is read or written outside the jobs. Returns at once (one atomic load) when no job is
// pending anywhere; otherwise waits for the jobs that write `master`, and rethrows a job's error once.
void wait_master(const void* master);
// Waits for every pending job of every pipeline; rethrows a job's error once.
void drain_all();

// Ledger T137 (surogate_fork/cpu_embed_split.h). The same waits without the jobs marked deferred: the remainder of a
// split embedding update, which may run during the next backward. wait_master_but_deferred(master) waits for the
// master's other jobs (the rows the next forward reads).
void wait_master_but_deferred(const void* master);
void drain_all_but_deferred();
// What DslGradStore::start_micro_step calls before it touches the host gradients: micro-step 0 waits for every job
// but the deferred ones (upstream T122: drain_all at micro-step 0), unless T13's upstream memset
// (SUROGATE_FORK_HOST_GRAD_MEMSET=1) zeroes every host gradient next; later micro-steps wait for all (there is no
// pending job then unless a deferred one is still running).
void drain_for_micro_step(int micro_step);
// Ledger T138 (surogate_fork/cpu_resident_state.h): masters another module updates outside the jobs (a device
// kernel). Once installed, wait_master() and wait_master_but_deferred() also call wait_master(master), and every drain
// calls drain(); wait_master_for_copy() calls wait_master_on(master, stream) instead of a host wait. nullptr (the
// default) adds nothing. The functions are called on the rank thread.
struct ExternalWaits {
    void (*wait_master)(const void* master);              // the host waits for the master's update
    bool (*wait_master_on)(const void* master, void* stream);  // `stream` waits for it; false: not one of these
    void (*drain)();                                       // the host waits for every update in flight
};
void set_external_waits(const ExternalWaits* waits);
// What gather_block calls before it copies a master (ledger T122, T138): waits for the master's jobs on the host, as
// wait_master(); a master an external owner updates is waited for on `stream` (a cudaStream_t) only, so the rank thread
// keeps enqueueing.
void wait_master_for_copy(const void* master, void* stream);
// Whether a job writing `master` is pending.
[[nodiscard]] bool is_pending(const void* master);
// Masters with a pending job (tests and logs).
[[nodiscard]] std::size_t pending_masters();

}  // namespace surogate_fork::cpu_step_pipeline
