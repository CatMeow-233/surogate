// Host check of ledger T89's CUDA-free policy (surogate_fork/decode_pdl_policy.h), the header the
// kernels' translation unit compiles: the switch value, the decode widths, the norm blocks and their
// register budgets. Run by fork/patches/tests/native/test_decode_pdl.py with one case name per run.

#include "surogate_fork/decode_pdl_policy.h"

#include <cstdio>
#include <cstring>
#include <initializer_list>

namespace pdl = surogate_fork::decode_pdl;

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

void switch_values() {
    expect(pdl::switch_value_on("1"), "\"1\" is on");
    for (const char* off : {"0", "", "true", "on", "yes", "1 ", " 1", "01", "2"}) {
        expect(!pdl::switch_value_on(off), "anything but \"1\" is off");
    }
    expect(!pdl::switch_value_on(nullptr), "unset is off");
}

void decode_widths() {
    expect(!pdl::decode_width(0) && !pdl::decode_width(-1), "no empty or negative call");
    for (int t = 1; t <= 8; ++t) { expect(pdl::decode_width(t), "1..8 columns are decode widths"); }
    expect(!pdl::decode_width(9) && !pdl::decode_width(65535) && !pdl::decode_width(1LL << 40),
           "prefill widths keep upstream's launch");
    expect(pdl::kMaxTokens == 8, "the widest decode call is 8 columns (MTP verify, narrow rounds)");
}

void norm_blocks() {
    for (int block = 0; block <= 1024; ++block) {
        const bool listed = block == 128 || block == 256 || block == 512;
        expect(pdl::norm_block(block) == listed, "the twin exists for blocks 128, 256 and 512 only");
    }
    // launch_rmsnorm's kRmsCtaMaxPairs<Block>: 8 at 512, else 6 (pinned against rmsnorm.cu by the
    // Python test); the twin must be the instantiation launch_rmsnorm_cta launches.
    expect(pdl::norm_max_pairs(512) == 8 && pdl::norm_max_pairs(256) == 6 && pdl::norm_max_pairs(128) == 6,
           "register budget per block");
    // Every pair of a row is owned: Block * MaxPairs * 2 covers the widths that reach the CTA kernel
    // (up to 8192 at 512 threads, 3072 at 256, 1536 at 128; rmsnorm_cta_block).
    expect(512 * pdl::norm_max_pairs(512) * 2 >= 8192, "512 threads cover 8192");
    expect(256 * pdl::norm_max_pairs(256) * 2 >= 3072, "256 threads cover 3072");
    expect(128 * pdl::norm_max_pairs(128) * 2 >= 1536, "128 threads cover 1536");
}

void kinds() {
    expect(pdl::kKinds == 7, "seven counted kinds");
    expect(static_cast<int>(pdl::Kind::FusedNormQ8) == pdl::kKinds - 1, "kinds are dense from 0");
}

} // namespace

int main(int argc, char** argv) {
    struct Case { const char* name; void (*run)(); };
    const Case cases[] = {{"switch_values", switch_values}, {"decode_widths", decode_widths},
                          {"norm_blocks", norm_blocks}, {"kinds", kinds}};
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
