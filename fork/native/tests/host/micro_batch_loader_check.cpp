// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Host checks for fork ledger T100 (surogate/_fork/micro_batch_auto.py) against the production DataLoader
// (csrc/src/runtime/training/dataloader.cpp), without a GPU.
//
// The trainer reads a step as GA loads of one loader chunk (gpus x B rows), each after `if not has_next():
// advance_epoch()`, behind a step-level `has_next(GA)` check. A planned split (k x B, GA / k) keeps the loader's
// chunk size, checks `has_next(total_batch_size // chunk_size)` = has_next(GA) at the step, and reads each of its
// GA / k micro-batches as k chunk loads with the same per-chunk check (`load_rows`). The checks below drive the real
// loader through both call sequences, written as the Python code issues them, and compare every row and the loader
// state after every step, over several files, epochs and tails; then three negative controls show why each part
// is needed. Token value = absolute token position in its file plus a per-file offset, so a row names its source.
//
// Usage: micro_batch_loader_check <work dir>. Prints "ok <name>" or "FAIL <name>: <why>" per check; the exit
// status is the number of failures.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "runtime/training/dataloader.h"
#include "utilities/tensor.h"

namespace {

int g_failures = 0;

void report(const char* name, bool ok, const std::string& why = {}) {
    if (ok) {
        std::printf("ok %s\n", name);
    } else {
        std::printf("FAIL %s: %s\n", name, why.c_str());
        ++g_failures;
    }
    std::fflush(stdout);
}

// A version-2 token file (BIN.TOK header of 256 int32, tokens from byte 1024), no masks, overlapping windows.
void write_tokens(const std::string& path, int n, int offset, bool non_overlapping) {
    int header[256] = {};
    std::memcpy(header, "BIN.TOK\n", 8);
    header[2] = 2;
    header[3] = 4;
    header[4] = n;
    header[5] = 1 << 20;
    header[6] = 0;
    header[7] = non_overlapping ? 1 : 0;
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    for (int i = 0; i < n; ++i) {
        const int v = offset + i;
        out.write(reinterpret_cast<const char*>(&v), 4);
    }
}

Tensor view(std::vector<int>& buf, long rows, long cols, long row0 = 0) {
    Tensor t = Tensor::empty(ETensorDType::INT32, {rows, cols});
    t.Data = reinterpret_cast<std::byte*>(buf.data() + row0 * cols);
    return t;
}

struct Trace {
    std::vector<int> inputs, targets, positions;
    std::vector<std::string> states;  // loader state after every step
    int step_drops = 0;               // epochs advanced by the step check (a short tail dropped)
    int inside_steps = 0;             // epochs advanced between two micro-steps of one step
};

std::string state(const DataLoader& d) {
    return std::to_string(d.epoch()) + "/" + std::to_string(d.file_index()) + "/" + std::to_string(d.chunk_index());
}

// One load of `rows` rows at row offset `row0` of the step buffers.
void load(DataLoader& d, std::vector<int>& in, std::vector<int>& tg, std::vector<int>& pos, int T, int row0, int rows) {
    Tensor i = view(in, rows, T, row0), t = view(tg, rows, T, row0), p = view(pos, rows, T, row0);
    d.load_batch(i, t, &p);
}

struct Geometry {
    int T;     // sequence length
    int unit;  // rows per loader chunk: gpus x configured B
    int accum; // configured GA
};

// The configured loop (trainer.py run_training_loop, full-step branch): step check, then per micro-step check + load.
Trace configured(DataLoader& d, const Geometry& g, int steps) {
    Trace tr;
    const int rows = g.unit * g.accum;
    std::vector<int> in(rows * g.T), tg(rows * g.T), pos(rows * g.T);
    for (int s = 0; s < steps; ++s) {
        if (!d.has_next(g.accum)) {
            d.advance_epoch();
            ++tr.step_drops;
        }
        for (int m = 0; m < g.accum; ++m) {
            if (!d.has_next(1)) {
                d.advance_epoch();
                ++tr.inside_steps;
            }
            load(d, in, tg, pos, g.T, m * g.unit, g.unit);
        }
        tr.inputs.insert(tr.inputs.end(), in.begin(), in.end());
        tr.targets.insert(tr.targets.end(), tg.begin(), tg.end());
        tr.positions.insert(tr.positions.end(), pos.begin(), pos.end());
        tr.states.push_back(state(d));
    }
    return tr;
}

// The planned loop: step check on loader chunks (`step_chunks`), per micro-step check, then load_rows
// (split = true: k chunk loads with the per-chunk check; split = false: one load of the whole micro-batch).
Trace planned(DataLoader& d, const Geometry& g, int k, int steps, int step_chunks, bool split) {
    Trace tr;
    const int rows = g.unit * g.accum;
    const int micro = g.unit * k;
    std::vector<int> in(rows * g.T), tg(rows * g.T), pos(rows * g.T);
    for (int s = 0; s < steps; ++s) {
        if (!d.has_next(step_chunks)) d.advance_epoch();
        for (int m = 0; m < g.accum / k; ++m) {
            if (!d.has_next(1)) d.advance_epoch();
            if (!split) {
                load(d, in, tg, pos, g.T, m * micro, micro);
                continue;
            }
            for (int j = 0; j < k; ++j) {  // load_rows
                if (j > 0 && !d.has_next(1)) d.advance_epoch();
                load(d, in, tg, pos, g.T, m * micro + j * g.unit, g.unit);
            }
        }
        tr.inputs.insert(tr.inputs.end(), in.begin(), in.end());
        tr.targets.insert(tr.targets.end(), tg.begin(), tg.end());
        tr.positions.insert(tr.positions.end(), pos.begin(), pos.end());
        tr.states.push_back(state(d));
    }
    return tr;
}

struct Data {
    std::vector<std::string> files;
};

Data make(const std::string& dir, const std::string& tag, const std::vector<int>& sizes, bool non_overlapping) {
    Data out;
    for (std::size_t f = 0; f < sizes.size(); ++f) {
        const std::string path = dir + "/" + tag + "_" + std::to_string(f) + ".bin";
        write_tokens(path, sizes[f], static_cast<int>(f) * 10000000, non_overlapping);
        out.files.push_back(path);
    }
    return out;
}

std::string first_difference(const Trace& a, const Trace& b, int stride) {
    if (a.states != b.states) {
        for (std::size_t s = 0; s < a.states.size() && s < b.states.size(); ++s) {
            if (a.states[s] != b.states[s]) {
                return "loader state after step " + std::to_string(s) + ": " + a.states[s] + " vs " + b.states[s];
            }
        }
        return "different step counts";
    }
    for (std::size_t i = 0; i < a.inputs.size(); ++i) {
        if (a.inputs[i] != b.inputs[i] || a.targets[i] != b.targets[i] || a.positions[i] != b.positions[i]) {
            return "row " + std::to_string(i / stride) + " differs (token " + std::to_string(a.inputs[i]) + " vs " +
                   std::to_string(b.inputs[i]) + ")";
        }
    }
    return {};
}

bool same(const Trace& a, const Trace& b, int stride, std::string& why) {
    why = first_difference(a, b, stride);
    return why.empty();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::printf("FAIL setup: usage: micro_batch_loader_check <work dir>\n");
        return 1;
    }
    const std::string dir = argv[1];

    // Geometry: T=16, gpus x B = 2 rows per chunk (32 tokens), GA=4, so k in {2, 4}. The files hold 7, 2 and 5
    // chunks (14 an epoch, not a multiple of 4, and a file shorter than a step), so steps cross files, epochs end
    // with a dropped tail and, when the short file comes last, inside a step; twelve epochs see several file orders.
    const Geometry g{16, 2, 4};
    const std::vector<int> sizes = {32 * 7 + 1, 32 * 2 + 9, 32 * 5 + 3};
    const int steps = 12 * 14 / 4;
    const int stride = g.T;

    {  // 1. Every row, in order, and the loader state after every step are those of the configured loop.
        bool ok = true;
        std::string why;
        for (bool non_overlapping : {false, true}) {
            const Data data = make(dir, non_overlapping ? "pad" : "stream", sizes, non_overlapping);
            for (int k : {2, 4}) {
                DataLoader a(data.files, g.unit * g.T, 0, 1, 7);
                DataLoader b(data.files, g.unit * g.T, 0, 1, 7);
                const Trace ta = configured(a, g, steps);
                const Trace tb = planned(b, g, k, steps, g.accum, /*split=*/true);
                if (!same(ta, tb, stride, why)) {
                    ok = false;
                    why = (non_overlapping ? "padded shard, k=" : "token stream, k=") + std::to_string(k) + ": " + why;
                    break;
                }
                // The data must exercise both epoch ends: a tail dropped at a step and an epoch inside a step.
                if (std::stoi(ta.states.back()) < 8 || ta.step_drops == 0 || ta.inside_steps == 0) {
                    ok = false;
                    why = "the data does not exercise the epoch ends: epoch " + ta.states.back() + ", " +
                          std::to_string(ta.step_drops) + " step drops, " + std::to_string(ta.inside_steps) +
                          " epochs inside a step";
                    break;
                }
            }
            if (!ok) break;
        }
        report("planned_split_reads_the_configured_rows_in_order_over_files_and_epochs", ok, why);
    }

    {  // 2. A resume: the loader state after step s of one split restores the other split's next step.
        const Data data = make(dir, "resume", sizes, false);
        DataLoader a(data.files, g.unit * g.T, 0, 1, 11);
        const Trace first = planned(a, g, 4, 9, g.accum, true);  // nine steps planned at k=4
        const std::uint64_t seed = a.seed();
        const int epoch = a.epoch(), file = a.file_index(), chunk = a.chunk_index();
        DataLoader resumed(data.files, g.unit * g.T, 0, 1, 11);
        resumed.set_state(seed, epoch, file, chunk);
        const Trace rest_configured = configured(resumed, g, 12);  // resumed with the configured split
        DataLoader whole(data.files, g.unit * g.T, 0, 1, 11);
        const Trace reference = configured(whole, g, 21);
        std::string why;
        bool ok = first.inputs.size() * 21 == reference.inputs.size() * 9;
        const std::size_t cut = first.inputs.size();
        ok = ok && std::equal(first.inputs.begin(), first.inputs.end(), reference.inputs.begin()) &&
             std::equal(rest_configured.inputs.begin(), rest_configured.inputs.end(), reference.inputs.begin() + cut);
        if (!ok) why = "a resume under another split does not continue at the same row";
        report("resume_under_another_split_continues_at_the_same_row", ok, why);
    }

    {  // 3. Negative control: one load of the whole k-chunk micro-batch (no per-chunk check) fails or diverges.
        const Data data = make(dir, "neg_unsplit", sizes, false);
        DataLoader a(data.files, g.unit * g.T, 0, 1, 7);
        DataLoader b(data.files, g.unit * g.T, 0, 1, 7);
        const Trace ta = configured(a, g, steps);
        bool threw = false;
        std::string why;
        try {
            const Trace tb = planned(b, g, 4, steps, g.accum, /*split=*/false);
            threw = same(ta, tb, stride, why) ? false : true;
            why = threw ? "" : "an unsplit load matched: the control proves nothing";
        } catch (const std::exception& e) {
            threw = true;  // "No more files to load": a k-chunk load ran past the last file
        }
        report("negative_control_one_load_per_micro_batch_runs_past_an_epoch_end", threw, why);
    }

    {  // 4. Negative control: the step check on micro-steps (GA / k) instead of loader chunks keeps a short tail.
        const Data data = make(dir, "neg_step", sizes, false);
        DataLoader a(data.files, g.unit * g.T, 0, 1, 7);
        DataLoader b(data.files, g.unit * g.T, 0, 1, 7);
        const Trace ta = configured(a, g, steps);
        std::string why;
        bool differs = false;
        try {
            const Trace tb = planned(b, g, 4, steps, g.accum / 4, true);
            differs = !same(ta, tb, stride, why);
        } catch (const std::exception&) {
            differs = true;
        }
        report("negative_control_step_check_in_micro_steps_reads_other_rows", differs,
               differs ? "" : "a micro-step step check matched: the control proves nothing");
    }

    {  // 5. Negative control: a loader built with the planned unit shuffles other chunks (another row order).
        // Larger files: every file must hold a chunk of the larger unit (the loader does not skip a file that
        // holds none; the planner keeps such splits away from the evaluation files, see micro_batch_auto.py).
        const Data data = make(dir, "neg_unit", {32 * 4 * 7 + 1, 32 * 4 * 2 + 9, 32 * 4 * 5 + 3}, false);
        DataLoader a(data.files, g.unit * g.T, 0, 1, 7);
        DataLoader b(data.files, 4 * g.unit * g.T, 0, 1, 7);
        const Trace ta = configured(a, g, 6);
        const Geometry big{g.T, 4 * g.unit, 1};
        const Trace tb = configured(b, big, 6);
        std::string why;
        const bool differs = !std::equal(ta.inputs.begin(), ta.inputs.end(), tb.inputs.begin());
        report("negative_control_loader_with_the_planned_unit_reads_another_order", differs,
               differs ? "" : "the larger unit gave the same order: the control proves nothing");
    }

    return g_failures;
}
