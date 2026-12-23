// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Functions team.cpp exports to team_check.cpp. The checker does not include surogate_fork/omp_team.h itself:
// compiled without OpenMP, its inline definitions would differ from the library's.
#pragma once

#include <cstddef>
#include <sched.h>

struct RegionReport {
    int planned;  // OmpTeam(n).threads
    int threads;  // omp_get_num_threads() inside the region
    bool inside;  // every team thread's affinity is within the caller's
};

std::size_t fork_omp_min_parallel_elems();
std::size_t fork_ordered_sum_block();
long long fork_omp_sharer_window_ns();
int fork_omp_max_threads();
int fork_omp_thread_limit();
bool fork_omp_dynamic();
RegionReport fork_omp_region(std::size_t n);
double fork_ordered_sum(const float* d, std::size_t n, int threads);
double fork_ordered_sum_auto(const float* d, std::size_t n);
// ordered_block_sum with the interleaved block sums of SUROGATE_FORK_CPU_NORM_ILP=1 (ledger T39) on or off.
double fork_ordered_sum_ilp(const float* d, std::size_t n, int threads, bool ilp);
// Synthetic callers for the sharing rule: slot `id` stands for one thread, `now_ns` is its clock, `group` its
// serial group (nullptr: none), `reserved` the CPUs it leaves to another member of its group (1 for a grouped host
// function, as OmpTeam(n, OmpHostFunction{group}) passes).
int fork_slot_enter(int id,
                    const cpu_set_t& mask,
                    long long now_ns,
                    int max_threads,
                    const void* group = nullptr,
                    int reserved = 0);
void fork_slot_leave(int id, long long now_ns);
void fork_slot_destroy(int id);
// set_omp_serial_group() for the calling thread, run inside the library, whose thread_local it sets.
void fork_set_omp_serial_group(const void* group);
// set_omp_serial_group_beside() (beside = true) or set_omp_serial_group(), then the `reserved` the calling thread's
// OmpTeam(n) would pass (ledger T123: the norm-partials host function runs beside the rank thread).
int fork_team_reserved(const void* group, bool beside);
