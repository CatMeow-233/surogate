// Host check of ledger T97's CUDA-free rule (surogate_fork/nvfp4_fp4_sched.h), the header the training NVFP4
// GEMM's dispatch (fork/native/src/nvfp4_sm120_streamk.cu) compiles: the switch values, upstream's rule under the
// default, the waves, the auto rule on the Qwen3 shapes, and CUTLASS's stream-K decomposition as the header models
// it (the known answers below are what fork/native/bench/fp4-streamk/probe.cu printed from CUTLASS v4.6.1's own
// parameters). Run by fork/patches/tests/native/test_fp4_sched.py with one case name per run.

#include "surogate_fork/nvfp4_fp4_sched.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>

namespace fs = surogate_fork::fp4_sched;

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

constexpr int kSms = 170;

void switch_values() {
    expect(fs::parse_mode(nullptr) == fs::Mode::Dp, "unset is upstream's");
    for (const char* dp : {"", "dp", "DP", "sk ", " auto", "1", "streamk", "dp256"}) {
        expect(fs::parse_mode(dp) == fs::Mode::Dp, "anything but sk, auto and dp128 is upstream's");
    }
    expect(fs::parse_mode("sk") == fs::Mode::Sk, "sk");
    expect(fs::parse_mode("auto") == fs::Mode::Auto, "auto");
    expect(fs::parse_mode("dp128") == fs::Mode::Dp128, "dp128");
    expect(std::strcmp(fs::kSwitch, "SUROGATE_FORK_FP4_SCHED") == 0, "switch name");
}

void default_is_upstream() {
    // matmul_cutlass_fp4_sm120_alpha: small kernel below M = 512, large from it, in every shape.
    for (int m : {1, 64, 128, 511, 512, 513, 1024, 4096, 24576}) {
        for (int n : {128, 1024, 3840, 4096, 24576}) {
            for (int k : {128, 1024, 4096, 24576}) {
                const fs::Kernel kernel = fs::pick(fs::Mode::Dp, m, n, k, kSms);
                expect(kernel == (m < 512 ? fs::Kernel::Dp128 : fs::Kernel::Dp256), "dp is upstream's rule");
                expect(fs::pick(fs::Mode::Dp, m, n, k, 0) == kernel, "the SM count does not matter under dp");
                for (fs::Mode mode : {fs::Mode::Sk, fs::Mode::Auto, fs::Mode::Dp128}) {
                    if (m < 512) {
                        expect(fs::pick(mode, m, n, k, kSms) == fs::Kernel::Dp128, "M < 512 unchanged");
                    }
                }
            }
        }
    }
    expect(fs::pick(fs::Mode::Sk, 4096, 4096, 4096, kSms) == fs::Kernel::Sk256, "sk forces stream-K");
    expect(fs::pick(fs::Mode::Dp128, 4096, 4096, 4096, kSms) == fs::Kernel::Dp128, "dp128 forces the 128 tile");
}

void waves() {
    // The roadmap's numbers: 512 tiles take 4 waves on 170 SMs, 75% busy; 480 tiles 3 waves, 94%.
    const fs::Grid a = fs::data_parallel_grid(4096, 4096, fs::kLargeTileM, kSms);
    expect(a.tiles == 512 && a.waves == 4 && std::fabs(a.efficiency - 512.0 / 680.0) < 1e-12, "512 tiles");
    const fs::Grid b = fs::data_parallel_grid(4096, 3840, fs::kLargeTileM, kSms);
    expect(b.tiles == 480 && b.waves == 3, "480 tiles");
    // Data-parallel time ratio of the roadmap's microbenchmark: 4/3 for 4096/3840 of the work.
    const fs::Estimate ea = fs::estimate(4096, 4096, 24576, kSms, 0.0);
    const fs::Estimate eb = fs::estimate(4096, 3840, 24576, kSms, 0.0);
    expect(std::fabs(ea.dp256 / eb.dp256 - 4.0 / 3.0) < 1e-12, "1.33x time for 1.067x work");
    expect(fs::data_parallel_grid(0, 4096, 256, kSms).tiles == 0, "empty problem");
    expect(fs::data_parallel_grid(4096, 4096, 256, 0).tiles == 0, "no SMs");
    expect(fs::data_parallel_grid(4097, 4097, 256, kSms).tiles == 17 * 33, "partial tiles round up");
}

struct Known {
    int m, n, k;
    long long sk_tiles, sk_units, dp_tiles;
};

void stream_k_split() {
    // CUTLASS v4.6.1, DecompositionMode::StreamK, 170 SMs (probe.cu's output).
    const Known known[] = {
        {4096, 4096, 1024, 0, 0, 512},      // 8 k-blocks: no work to split
        {4096, 1024, 4096, 128, 170, 0},    // one partial wave
        {1024, 2048, 4096, 64, 170, 0},     // 0.6B o wgrad, 38% busy
        {4096, 4096, 2048, 172, 170, 340},  // 512 tiles: two DP waves, then 172 tiles over 170 units
        {4096, 4096, 4096, 172, 170, 340},
        {4096, 12288, 4096, 176, 170, 1360},
        {19456, 2560, 4096, 330, 170, 1190},
        {6144, 1024, 4096, 192, 170, 0},
        {4096, 2560, 4096, 320, 170, 0},  // 320 tiles: below two full waves, all stream-K
    };
    for (const Known& c : known) {
        const fs::StreamKSplit s = fs::stream_k_split(c.m, c.n, c.k, kSms);
        expect(s.sk_tiles == c.sk_tiles && s.sk_units == c.sk_units && s.dp_tiles == c.dp_tiles,
               "the header's decomposition is CUTLASS's");
    }
    const fs::StreamKSplit whole = fs::stream_k_split(17 * 256, 20 * 128, 4096, kSms);  // 340 tiles = 2 waves
    expect(whole.sk_units == 0 && whole.dp_tiles == 340, "whole waves stay data-parallel");
    const fs::StreamKSplit few = fs::stream_k_split(512, 128, 2048, kSms);  // 2 tiles x 16 k-blocks / 8 = 4 units
    expect(few.sk_tiles == 2 && few.sk_units == 4 && few.kblocks_per_unit == 8, "few k-blocks use fewer units");
}

struct Linear {
    int out, in;
};

void auto_rule() {
    // Qwen3 8B at 4096 tokens: which of its 12 GEMMs auto sends to stream-K (fork/docs/performance.md, T97).
    const Linear l8[] = {{6144, 4096}, {4096, 4096}, {24576, 4096}, {4096, 12288}};
    int sk = 0;
    for (const Linear& l : l8) {
        const int shapes[3][3] = {{4096, l.out, l.in}, {4096, l.in, l.out}, {l.out, l.in, 4096}};
        for (const auto& s : shapes) {
            sk += fs::pick(fs::Mode::Auto, s[0], s[1], s[2], kSms) == fs::Kernel::Sk256 ? 1 : 0;
        }
    }
    expect(sk == 6, "8B: qkv dgrad, o fwd/dgrad/wgrad, gate_up dgrad, down fwd");
    expect(fs::pick(fs::Mode::Auto, 4096, 4096, 4096, kSms) == fs::Kernel::Sk256, "75% busy goes to stream-K");
    expect(fs::pick(fs::Mode::Auto, 4096, 24576, 4096, kSms) == fs::Kernel::Dp256, "95% busy stays");
    expect(fs::pick(fs::Mode::Auto, 4096, 4096, 1024, kSms) == fs::Kernel::Dp256, "8 k-blocks are never split");
    expect(fs::pick(fs::Mode::Auto, 4096, 4096, 2048, kSms) == fs::Kernel::Sk256, "512 tiles x 16 k-blocks split");
    // One partial wave of 128 tiles: up to 24 k-blocks a tile leave too little to amortise 5 k-blocks of fixup
    // (ceil(128 * 24 / 170) + 5 = 24, no gain); 32 k-blocks give 25 + 5 = 30 against 32.
    expect(fs::pick(fs::Mode::Auto, 4096, 1024, 2048, kSms) == fs::Kernel::Dp256, "128 tiles x 16 k-blocks stay");
    expect(fs::pick(fs::Mode::Auto, 4096, 1024, 3072, kSms) == fs::Kernel::Dp256, "128 tiles x 24 k-blocks stay");
    expect(fs::pick(fs::Mode::Auto, 4096, 1024, 4096, kSms) == fs::Kernel::Sk256, "128 tiles x 32 k-blocks split");
    expect(fs::pick(fs::Mode::Auto, 4096, 4096, 4096, 0) == fs::Kernel::Dp256, "no SM count: upstream's");
    // Every shape auto picks is one CUTLASS actually splits, and the estimate never predicts a loss there.
    for (int m : {512, 1024, 2048, 4096, 6144, 8192, 12288, 19456, 24576}) {
        for (int n : {1024, 2048, 2560, 3840, 4096, 6144, 9728, 12288, 19456, 24576}) {
            for (int k : {1024, 2048, 2560, 4096, 6144, 9728, 12288, 24576}) {
                if (fs::pick(fs::Mode::Auto, m, n, k, kSms) != fs::Kernel::Sk256) {
                    continue;
                }
                expect(fs::stream_k_split(m, n, k, kSms).sk_units > 0, "auto picks only split shapes");
                const fs::Estimate e = fs::estimate(m, n, k, kSms, 5.0);
                expect(e.sk256 <= 0.95 * e.dp256, "auto's shapes are estimated 5% faster at 5 k-blocks of fixup");
            }
        }
    }
}

void estimates() {
    // 8B o projection, 4096^3: data-parallel 4 waves x 32 k-blocks = 128; stream-K 2 waves x 32 + ceil(172*32/170)
    // = 64 + 33, plus the fixup.
    const fs::Estimate e = fs::estimate(4096, 4096, 4096, kSms, 2.0);
    expect(e.dp256 == 128.0 && e.sk256 == 64.0 + 33.0 + 2.0, "8B o forward");
    const fs::Estimate whole = fs::estimate(17 * 256, 20 * 128, 4096, kSms, 2.0);  // 340 tiles, whole waves
    expect(whole.sk256 == whole.dp256 && whole.dp256 == 2.0 * 32.0, "whole waves: stream-K is data-parallel");
    const fs::Estimate shortk = fs::estimate(4096, 4096, 1024, kSms, 2.0);  // 8 k-blocks: never split
    expect(shortk.sk256 == shortk.dp256, "short K: stream-K is data-parallel");
    const fs::Estimate covered = fs::estimate(512, 128, 2048, kSms, 2.0);  // 2 tiles, 4 units of 8 k-blocks
    expect(covered.sk256 == 8.0 + 2.0 && covered.dp256 == 16.0, "a split tile pays the fixup");
}

struct Case {
    const char* name;
    void (*run)();
};

constexpr Case kCases[] = {
    {"switch_values", switch_values},
    {"default_is_upstream", default_is_upstream},
    {"waves", waves},
    {"stream_k_split", stream_k_split},
    {"auto_rule", auto_rule},
    {"estimates", estimates},
};

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--list") == 0) {
        for (const Case& c : kCases) {
            std::printf("%s\n", c.name);
        }
        return 0;
    }
    if (argc != 2) {
        std::fprintf(stderr, "usage: fp4_sched_check <case>|--list\n");
        return 2;
    }
    for (const Case& c : kCases) {
        if (std::strcmp(argv[1], c.name) == 0) {
            c.run();
            if (failures == 0) {
                std::printf("PASS %s\n", c.name);
            }
            return failures == 0 ? 0 : 1;
        }
    }
    std::fprintf(stderr, "unknown case %s\n", argv[1]);
    return 2;
}
