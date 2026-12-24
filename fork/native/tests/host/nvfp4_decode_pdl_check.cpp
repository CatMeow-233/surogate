// Host check of ledger T145's CUDA-free policy (surogate_fork/nvfp4_decode_pdl_policy.h), the header
// the twins compile: the switch values, the L2 prefetch steps (every line of a weight row is named,
// whatever the row's alignment) and the prefetch row mapping (the rows each warp prefetches are the
// rows the upstream kernel's warp reads, and the grid covers every row once). Run by
// fork/patches/tests/native/test_nvfp4_decode_pdl.py with one case name per run.

#include "surogate_fork/nvfp4_decode_pdl_policy.h"

#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <set>
#include <vector>

namespace pdl = surogate_fork::nvfp4_decode_pdl;

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

void switch_values() {
    pdl::Mode mode = pdl::Mode::Prefetch;
    expect(pdl::parse_mode(nullptr, mode) && mode == pdl::Mode::Off, "unset is off");
    mode = pdl::Mode::Wait;
    expect(pdl::parse_mode("", mode) && mode == pdl::Mode::Off, "empty is off");
    mode = pdl::Mode::Wait;
    expect(pdl::parse_mode("0", mode) && mode == pdl::Mode::Off, "\"0\" is off");
    expect(pdl::parse_mode("1", mode) && mode == pdl::Mode::Wait, "\"1\" waits first");
    expect(pdl::parse_mode("2", mode) && mode == pdl::Mode::Prefetch, "\"2\" prefetches, then waits");
    for (const char* bad : {"3", "on", "true", "yes", "1 ", " 1", "01", "-1", "2x", "prefetch"}) {
        mode = pdl::Mode::Wait;
        expect(!pdl::parse_mode(bad, mode) && mode == pdl::Mode::Wait, "any other value is refused, mode untouched");
    }
    expect(std::strcmp(pdl::kSwitch, "SUROGATE_FORK_SERVE_NVFP4_DECODE_PDL") == 0, "the switch's name");
}

// The lines [first, last] of 128 bytes a row of `bytes` bytes starting at `base` touches, against the
// lines the prefetch steps name (each step names the line of one byte).
bool row_covered(long base, int bytes, int line_bytes) {
    std::set<long> named;
    for (int lane = 0; lane < pdl::kPrefetchLanes; ++lane) {
        for (int step = 0; step < pdl::prefetch_steps(bytes, lane); ++step) {
            const int offset = pdl::prefetch_offset(lane, step);
            if (offset < 0 || offset >= bytes) { return false; } // never outside the row
            named.insert((base + offset) / line_bytes);
        }
    }
    named.insert((base + bytes - 1) / line_bytes); // lane 0's last byte
    for (long line = base / line_bytes; line <= (base + bytes - 1) / line_bytes; ++line) {
        if (named.count(line) == 0) { return false; }
    }
    return static_cast<long>(named.size()) == (base + bytes - 1) / line_bytes - base / line_bytes + 1;
}

void prefetch_lines() {
    // Code bytes per row of every geometry the twins instantiate (K / 2): 2560, 4096, 5120, 6144,
    // 9216, 17408, and the generic K the GEMV is built for (multiples of 256 up to 32768).
    std::vector<int> widths = {1280, 2048, 2560, 3072, 4608, 8704};
    for (int k = 256; k <= 32768; k += 256) { widths.push_back(k / 2); }
    for (const int bytes : widths) {
        for (long base = 0; base < 256; base += 16) { // a row starts at a multiple of 32 bytes; 16 is stricter
            expect(row_covered(base, bytes, 128), "every 128-byte line of a row is named");
        }
        // Steps per lane: no lane issues more than ceil(bytes / 4096) prefetches.
        for (int lane = 0; lane < pdl::kPrefetchLanes; ++lane) {
            expect(pdl::prefetch_steps(bytes, lane) <= (bytes + 4095) / 4096, "a lane's steps are bounded");
        }
    }
    expect(pdl::prefetch_steps(64, 1) == 0 && pdl::prefetch_steps(64, 0) == 1, "short rows: lane 0 alone");
}

// upstream nvfp4_gemv_kernel's row of (block, warp, local_row), as its body computes it.
int upstream_gemv_row(int block_x, int warp, int local_row, int rows_per_cta, int rows_per_warp) {
    const int kCtasPerM128 = 128 / rows_per_cta;
    const int m_tile       = block_x / kCtasPerM128;
    const int cta_in_tile  = block_x - m_tile * kCtasPerM128;
    const int rmod_base    = cta_in_tile * (rows_per_cta / 4);
    const int flat_row0    = warp * rows_per_warp;
    const int flat_row     = flat_row0 + local_row;
    const int rmod         = rmod_base + flat_row / 4;
    const int quartile     = flat_row & 3;
    return m_tile * 128 + rmod + quartile * 32;
}

void gemv_rows() {
    // (warps per CTA, rows per warp): the production schedule (8, 2) and the 2,560-row residuals' (4, 2).
    for (const auto& [warps, rows_per_warp] : {std::pair{8, 2}, std::pair{4, 2}}) {
        const int rows_per_cta = warps * rows_per_warp;
        for (const int n : {2560, 5120, 10240, 14336, 34816}) {
            std::vector<int> seen(n, 0);
            for (int block = 0; block < n / rows_per_cta; ++block) {
                for (int warp = 0; warp < warps; ++warp) {
                    for (int r = 0; r < rows_per_warp; ++r) {
                        const int row = pdl::gemv_row(block, warp, r, rows_per_cta, rows_per_warp);
                        expect(row == upstream_gemv_row(block, warp, r, rows_per_cta, rows_per_warp),
                               "the prefetched row is the row the upstream warp reads");
                        if (row >= 0 && row < n) { ++seen[row]; }
                    }
                }
            }
            bool once = true;
            for (const int s : seen) { once = once && s == 1; }
            expect(once, "the grid prefetches every row exactly once");
        }
    }
}

void swiglu_rows() {
    // nvfp4_linear_swiglu_decode_kernel: 8 warps, 34816 rows = gate 17408 | up 17408.
    constexpr int kWarps = 8, kIntermediate = 17408;
    std::vector<int> seen(2 * kIntermediate, 0);
    for (int block = 0; block < kIntermediate / kWarps; ++block) {
        for (int warp = 0; warp < kWarps; ++warp) {
            // upstream's arithmetic, as its body writes it
            const int kCtasPerM128 = 128 / kWarps;
            const int m_tile       = block / kCtasPerM128;
            const int cta_in_tile  = block - m_tile * kCtasPerM128;
            const int flat_pair    = cta_in_tile * kWarps + warp;
            const int gate_row     = m_tile * 128 + (flat_pair >> 2) + (flat_pair & 3) * 32;
            const int gate         = pdl::swiglu_row(block, warp, 0, kWarps, kIntermediate);
            const int up           = pdl::swiglu_row(block, warp, 1, kWarps, kIntermediate);
            expect(gate == gate_row && up == gate_row + kIntermediate, "the prefetched gate and up rows are upstream's");
            if (gate >= 0 && gate < 2 * kIntermediate) { ++seen[gate]; }
            if (up >= 0 && up < 2 * kIntermediate) { ++seen[up]; }
        }
    }
    bool once = true;
    for (const int s : seen) { once = once && s == 1; }
    expect(once, "the grid prefetches every gate and up row exactly once");
}

void kinds() {
    expect(pdl::kKinds == 2, "two counted kinds");
    expect(static_cast<int>(pdl::Kind::SwigluGemv) == pdl::kKinds - 1, "kinds are dense from 0");
}

} // namespace

int main(int argc, char** argv) {
    struct Case { const char* name; void (*run)(); };
    const Case cases[] = {{"switch_values", switch_values}, {"prefetch_lines", prefetch_lines},
                          {"gemv_rows", gemv_rows}, {"swiglu_rows", swiglu_rows}, {"kinds", kinds}};
    if (argc == 2 && std::strcmp(argv[1], "--list") == 0) {
        for (const Case& c : cases) { std::printf("%s\n", c.name); }
        return 0;
    }
    if (argc != 2) {
        std::printf("usage: %s <case> | --list\n", argv[0]);
        return 2;
    }
    for (const Case& c : cases) {
        if (std::strcmp(argv[1], c.name) == 0) {
            c.run();
            if (failures == 0) { std::printf("PASS %s\n", c.name); }
            return failures == 0 ? 0 : 1;
        }
    }
    std::printf("unknown case %s\n", argv[1]);
    return 2;
}
