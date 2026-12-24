// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// The 256 device threads of one CUDA block as cooperative fibers on one host thread, for the host checks that run
// device code as it stands in the sources (ledger T38, T42, T127, T128, T148). A fiber runs until it waits at a barrier,
// then the next one runs, so a check needs one CPU however many device threads it models: with one host thread each,
// nearly all the time went into waking 256 of them at every __syncthreads.
//
// The order is fixed, so a result repeats. It turns round at every barrier (0..255, then 255..0) and the first pass
// starts the other way in every second block: code that reads what another thread writes without a __syncthreads in
// between sees the old value from the threads that run later, in one of the two directions at the latest. A barrier
// that can never fill, because a thread left the block or waits elsewhere, ends the program with a message; on a GPU it
// is undefined behaviour. What fibers cannot show is a race inside one statement; the device atomics are atomic here
// because nothing interrupts them.

#pragma once

#include <sys/mman.h>
#include <ucontext.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <functional>

namespace surogate_fork::probe {

class Fibers;
inline Fibers* g_fibers = nullptr;

/// Stands in for __syncthreads (count 256) or the implicit barrier of a warp shuffle (count 32).
class FiberBarrier {
public:
    explicit FiberBarrier(unsigned count) : count_(count) {}
    inline void arrive_and_wait();

private:
    friend class Fibers;
    unsigned count_;
    unsigned arrived_ = 0;
    unsigned long long generation_ = 0;
};

class Fibers {
public:
    static constexpr unsigned kThreads = 256;
    static constexpr std::size_t kStack = std::size_t{1} << 20;  // address space; pages are used as they are touched

    /// `thread_index` is the variable the device code reads as threadIdx.x; it holds the running fiber's number.
    explicit Fibers(unsigned int& thread_index) : index_(thread_index) {
        const std::size_t page = 4096;
        void* memory = mmap(nullptr, kThreads * kStack, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (memory == MAP_FAILED) {
            std::perror("probe_fibers: mmap");
            std::exit(2);
        }
        stacks_ = static_cast<char*>(memory);
        for (unsigned t = 0; t < kThreads; ++t) {
            mprotect(stacks_ + t * kStack, page, PROT_NONE);  // a fiber that overruns its stack faults
            getcontext(&fibers_[t].context);
            fibers_[t].context.uc_stack.ss_sp = stacks_ + t * kStack + page;
            fibers_[t].context.uc_stack.ss_size = kStack - page;
            fibers_[t].context.uc_link = nullptr;
            makecontext(&fibers_[t].context, &Fibers::entry, 0);
        }
    }
    ~Fibers() {
        munmap(stacks_, kThreads * kStack);
    }
    Fibers(const Fibers&) = delete;
    Fibers& operator=(const Fibers&) = delete;

    /// Runs body once on every device thread; returns when all of them have left it.
    void run(const std::function<void()>& body) {
        g_fibers = this;  // a program may hold several, for example one per instantiation of a template
        body_ = &body;
        left_ = kThreads;
        for (Fiber& f : fibers_) {
            f.done = false;
            f.waits_for = nullptr;
        }
        const bool up = (blocks_++ & 1u) == 0;
        step_ = up ? 1u : kThreads - 1;
        current_ = up ? 0 : kThreads - 1;
        index_ = current_;
        swapcontext(&main_, &fibers_[current_].context);
    }

    /// Called by the running fiber: wait until `barrier` has seen count_ threads.
    void wait(FiberBarrier& barrier) {
        if (++barrier.arrived_ == barrier.count_) {
            barrier.arrived_ = 0;
            ++barrier.generation_;
            if (barrier.count_ == kThreads) {
                step_ = kThreads - step_;  // the last to arrive goes first, the others follow back the way they came
            }
            return;
        }
        fibers_[current_].waits_for = &barrier;
        fibers_[current_].generation = barrier.generation_;
        next();
    }

private:
    struct Fiber {
        ucontext_t context;
        FiberBarrier* waits_for = nullptr;
        unsigned long long generation = 0;
        bool done = false;
    };

    static void entry() {
        Fibers& self = *g_fibers;
        for (;;) {
            (*self.body_)();
            self.fibers_[self.current_].done = true;
            if (--self.left_ == 0) {
                const unsigned last = self.current_;
                swapcontext(&self.fibers_[last].context, &self.main_);
            } else {
                self.next();
            }
        }
    }

    bool runnable(const Fiber& f) const {
        return !f.done && (f.waits_for == nullptr || f.waits_for->generation_ != f.generation);
    }

    void next() {
        const unsigned from = current_;
        unsigned to = from;
        for (unsigned i = 0; i < kThreads; ++i) {
            to = (to + step_) % kThreads;
            if (runnable(fibers_[to])) {
                fibers_[to].waits_for = nullptr;
                current_ = to;
                index_ = to;
                if (to != from) {
                    swapcontext(&fibers_[from].context, &fibers_[to].context);
                }
                return;
            }
        }
        unsigned waiting = 0;
        for (const Fiber& f : fibers_) {
            waiting += f.done ? 0 : 1;
        }
        std::printf("FAIL block_barrier %u threads wait at a barrier that the other %u can no longer reach\n", waiting,
                    kThreads - waiting);
        std::fflush(stdout);
        std::exit(3);
    }

    unsigned int& index_;
    char* stacks_ = nullptr;
    Fiber fibers_[kThreads];
    ucontext_t main_{};
    const std::function<void()>* body_ = nullptr;
    unsigned current_ = 0, step_ = 1, left_ = 0, blocks_ = 0;
};

inline void FiberBarrier::arrive_and_wait() {
    g_fibers->wait(*this);
}

}  // namespace surogate_fork::probe
