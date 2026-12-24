// Ledger T125 host probe: the host half of ProgramImplCore::finish_staged_prompts against oracles.
// The program calls these header functions for the Candidate of a lane, the lanes one step takes,
// the gather (hidden columns, sampling configs, sampler positions) and the row-to-result mapping;
// here they run on host buffers and mock request types with the program's field names. Built and
// run by test_batched_finish.py; no CUDA.
#include "surogate_fork/batched_finish.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

namespace bf = surogate_fork::batched_finish;

static int failures = 0;
#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond);                \
            ++failures;                                                               \
        }                                                                             \
    } while (0)

// The fields candidate_of reads, named and typed like RequestControl, RequestControl::Prefill and
// SequenceState (the engine build compiles the same template against those).
enum class Bridge : unsigned char { None, BeforeSuffix, AfterExactHit };
struct VisionPlan {};
struct Vision {};
struct Staged {
    std::uint32_t cursor = 100, prompt_tokens = 100;
    const Vision* vision = nullptr;
    std::shared_ptr<VisionPlan> vision_plan;
    bool prepare_mtp = false;
    Bridge mtp_bridge = Bridge::None;
};
struct Constraint {};
struct GpuPrefix {};
struct Request {
    std::optional<Staged> prefill = Staged{};
    bool target_only = false;
    std::vector<int> next_token_candidates;
    int top_logprobs = -1, prompt_logprobs = -1;
    const Constraint* constraint = nullptr;
    std::shared_ptr<GpuPrefix> gpu_prefix, save_gpu_prefix;
};
struct Hidden {
    void* data = nullptr;
};
struct Sequence {
    bool tail_hidden_valid = true;
    Hidden tail_hidden;
};

static void candidate_tests() {
    int storage = 0;
    const Vision vision;
    const Constraint constraint;
    Sequence plain_sequence;
    plain_sequence.tail_hidden.data = &storage;
    // The plain request qualifies; each field the zero-suffix step branches on disqualifies it.
    {
        Request r;
        const bf::Candidate c = bf::candidate_of(r, plain_sequence, true, false, Bridge::None);
        CHECK(bf::eligible(c));
        CHECK(c.plain_backend && !c.adapters_enabled && c.at_end);
        CHECK(!bf::eligible(bf::candidate_of(r, plain_sequence, false, false, Bridge::None)));
        CHECK(!bf::eligible(bf::candidate_of(r, plain_sequence, true, true, Bridge::None)));
    }
    struct Case {
        const char* name;
        void (*apply)(Request&, Sequence&, const Vision&, const Constraint&);
        bool bf::Candidate::*field;
    };
    const Case cases[] = {
        {"cursor short", [](Request& r, Sequence&, const Vision&, const Constraint&) { r.prefill->cursor = 99; },
         &bf::Candidate::at_end},
        {"tail invalid", [](Request&, Sequence& s, const Vision&, const Constraint&) { s.tail_hidden_valid = false; },
         &bf::Candidate::at_end},
        {"tail null", [](Request&, Sequence& s, const Vision&, const Constraint&) { s.tail_hidden.data = nullptr; },
         &bf::Candidate::at_end},
        {"target only", [](Request& r, Sequence&, const Vision&, const Constraint&) { r.target_only = true; },
         &bf::Candidate::target_only},
        {"vision", [](Request& r, Sequence&, const Vision& v, const Constraint&) { r.prefill->vision = &v; },
         &bf::Candidate::vision},
        {"vision plan",
         [](Request& r, Sequence&, const Vision&, const Constraint&) { r.prefill->vision_plan = std::make_shared<VisionPlan>(); },
         &bf::Candidate::vision},
        {"decision", [](Request& r, Sequence&, const Vision&, const Constraint&) { r.next_token_candidates = {3}; },
         &bf::Candidate::decision},
        {"top logprobs", [](Request& r, Sequence&, const Vision&, const Constraint&) { r.top_logprobs = 0; },
         &bf::Candidate::scores},
        {"prompt logprobs", [](Request& r, Sequence&, const Vision&, const Constraint&) { r.prompt_logprobs = 0; },
         &bf::Candidate::scores},
        {"constraint", [](Request& r, Sequence&, const Vision&, const Constraint& c) { r.constraint = &c; },
         &bf::Candidate::constraint},
        {"gpu prefix", [](Request& r, Sequence&, const Vision&, const Constraint&) { r.gpu_prefix = std::make_shared<GpuPrefix>(); },
         &bf::Candidate::gpu_prefix},
        {"save gpu prefix",
         [](Request& r, Sequence&, const Vision&, const Constraint&) { r.save_gpu_prefix = std::make_shared<GpuPrefix>(); },
         &bf::Candidate::gpu_prefix},
        {"prepare mtp", [](Request& r, Sequence&, const Vision&, const Constraint&) { r.prefill->prepare_mtp = true; },
         &bf::Candidate::mtp_bridge},
        {"bridge before", [](Request& r, Sequence&, const Vision&, const Constraint&) { r.prefill->mtp_bridge = Bridge::BeforeSuffix; },
         &bf::Candidate::mtp_bridge},
        {"bridge after", [](Request& r, Sequence&, const Vision&, const Constraint&) { r.prefill->mtp_bridge = Bridge::AfterExactHit; },
         &bf::Candidate::mtp_bridge},
    };
    for (const Case& k : cases) {
        Request r;
        Sequence s = plain_sequence;
        k.apply(r, s, vision, constraint);
        const bf::Candidate c = bf::candidate_of(r, s, true, false, Bridge::None);
        const bool flag = c.*k.field;
        const bool expect_flag = k.field != &bf::Candidate::at_end;  // at_end goes false, the others true
        if (flag != expect_flag || bf::eligible(c)) {
            std::printf("FAIL candidate case %s\n", k.name);
            ++failures;
        }
    }
}

static void select_tests() {
    std::mt19937 rng(3);
    for (int trial = 0; trial < 20000; ++trial) {
        std::vector<std::uint32_t> lanes(rng() % 12);
        for (auto& lane : lanes) { lane = rng() % 9; }
        const unsigned mask = rng() % 512;
        const std::size_t capacity = rng() % 8;
        std::vector<std::uint32_t> finished{77};  // cleared by the call
        bf::select_lanes(lanes, capacity, [&](std::uint32_t lane) { return ((mask >> lane) & 1U) != 0; }, finished);
        std::vector<std::uint32_t> oracle;
        for (const auto lane : lanes) {
            bool dup = false;
            for (const auto o : oracle) { dup = dup || o == lane; }
            if (oracle.size() < capacity && ((mask >> lane) & 1U) && !dup) { oracle.push_back(lane); }
        }
        if (oracle.size() < 2) { oracle.clear(); }
        CHECK(finished == oracle);
    }
}

static void gather_tests() {
    std::mt19937 rng(5);
    for (int trial = 0; trial < 3000; ++trial) {
        const std::uint32_t lanes = 2 + rng() % 30;
        const std::size_t column = 8 * (1 + rng() % 6);       // bytes of one hidden column
        const std::size_t hidden_stride = column + 8 * (rng() % 2);  // a strided frame too
        const std::size_t config_bytes = 4 * (1 + rng() % 10);
        const std::size_t config_stride = config_bytes + 4 * (rng() % 3);
        const std::size_t capacity = 2 + rng() % 16;
        // Finished rows: distinct lanes in shuffled order.
        std::vector<std::uint32_t> all(lanes);
        for (std::uint32_t i = 0; i < lanes; ++i) { all[i] = i; }
        std::shuffle(all.begin(), all.end(), rng);
        const std::size_t n = std::min<std::size_t>(capacity, 1 + rng() % lanes);
        std::vector<std::uint32_t> finished(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(n));
        std::vector<std::vector<unsigned char>> tails(lanes);
        std::vector<std::uint32_t> prompt(lanes);
        for (std::uint32_t lane = 0; lane < lanes; ++lane) {
            tails[lane].resize(column);
            for (auto& b : tails[lane]) { b = static_cast<unsigned char>(rng()); }
            prompt[lane] = 1 + rng() % 100000;
        }
        std::vector<unsigned char> table(config_stride * lanes);
        for (auto& b : table) { b = static_cast<unsigned char>(rng()); }
        std::vector<unsigned char> frame(hidden_stride * capacity, 0xEE), configs(config_bytes * capacity, 0xEE);
        std::vector<bf::Copy> copies;
        std::vector<std::int32_t> positions{-5};
        bf::plan_rows(
            finished,
            [&](std::uint32_t lane) {
                return bf::LaneRow{.tail_hidden = tails[lane].data(), .tail_bytes = column, .prompt_tokens = prompt[lane]};
            },
            frame.data(), hidden_stride, column, table.data(), config_stride, configs.data(), config_bytes, copies,
            positions);
        for (const auto& c : copies) { std::memcpy(c.dst, c.src, c.bytes); }  // what cudaMemcpyAsync does
        CHECK(positions.size() == n);
        for (std::size_t r = 0; r < n; ++r) {
            const std::uint32_t lane = finished[r];
            CHECK(std::memcmp(frame.data() + r * hidden_stride, tails[lane].data(), column) == 0);
            CHECK(std::memcmp(configs.data() + r * config_bytes, table.data() + lane * config_stride, config_bytes) == 0);
            CHECK(positions[r] == static_cast<std::int32_t>(prompt[lane]));  // sample_from_hidden's position
        }
        // Nothing outside the n rows is written.
        for (std::size_t r = n; r < capacity; ++r) {
            for (std::size_t b = 0; b < column; ++b) { CHECK(frame[r * hidden_stride + b] == 0xEE); }
            for (std::size_t b = 0; b < config_bytes; ++b) { CHECK(configs[r * config_bytes + b] == 0xEE); }
        }
        // Results: row r's token and log-probability go to lane finished[r].
        std::vector<int> tokens(n);
        std::vector<float> logprobs(n);
        for (std::size_t r = 0; r < n; ++r) {
            tokens[r] = static_cast<int>(1000 + finished[r]);
            logprobs[r] = -static_cast<float>(finished[r]);
        }
        std::size_t emitted = 0;
        bf::for_each_result(std::span<const std::uint32_t>(finished), std::span<const int>(tokens),
                            std::span<const float>(logprobs),
                            [&](std::size_t r, std::uint32_t lane, std::span<const int> token, std::span<const float> lp) {
                                CHECK(r == emitted && lane == finished[r]);
                                CHECK(token.size() == 1 && lp.size() == 1);
                                CHECK(token.data() == &tokens[r] && lp.data() == &logprobs[r]);
                                CHECK(token[0] == static_cast<int>(1000 + lane) && lp[0] == -static_cast<float>(lane));
                                ++emitted;
                            });
        CHECK(emitted == n);
    }
    // A tail hidden that is not one frame column, or a position past int32: refused.
    std::vector<unsigned char> tail(16), frame(64), table(64), configs(64);
    std::vector<bf::Copy> copies;
    std::vector<std::int32_t> positions;
    const std::uint32_t lanes[] = {0, 1};
    bool threw = false;
    try {
        bf::plan_rows(std::span<const std::uint32_t>(lanes), [&](std::uint32_t) { return bf::LaneRow{tail.data(), 8, 5}; },
                      frame.data(), 16, 16, table.data(), 8, configs.data(), 8, copies, positions);
    } catch (const std::logic_error&) { threw = true; }
    CHECK(threw);
    threw = false;
    try {
        bf::plan_rows(std::span<const std::uint32_t>(lanes),
                      [&](std::uint32_t) { return bf::LaneRow{tail.data(), 16, 0x80000000U}; }, frame.data(), 16, 16,
                      table.data(), 8, configs.data(), 8, copies, positions);
    } catch (const std::logic_error&) { threw = true; }
    CHECK(threw);
    threw = false;
    try {
        const int one[] = {1};
        const float lp[] = {0.F};
        bf::for_each_result(std::span<const std::uint32_t>(lanes), std::span<const int>(one), std::span<const float>(lp),
                            [](std::size_t, std::uint32_t, std::span<const int>, std::span<const float>) {});
    } catch (const std::logic_error&) { threw = true; }
    CHECK(threw);
}

// The row buffer finish_staged_prompts allocates and slices (row_layout, rows_need_allocation): four
// regions in the order configs, positions, tokens, log-probabilities, each `capacity` rows long, each
// starting where the previous one ends, word-aligned, and the block exactly their sum. Every row of
// every region is written with a tag into a block of layout.bytes and read back, so an overlap, a gap
// or a region past the block's end is seen.
static void layout_tests() {
    for (const std::size_t config_bytes : {std::size_t(4), std::size_t(24), std::size_t(48)}) {
        for (std::size_t capacity = 1; capacity <= 40; ++capacity) {
            const bf::RowLayout l = bf::row_layout(capacity, config_bytes);
            CHECK(l.configs == 0);
            CHECK(l.positions == config_bytes * capacity);
            CHECK(l.tokens == l.positions + 4 * capacity);
            CHECK(l.logprobs == l.tokens + 4 * capacity);
            CHECK(l.bytes == (config_bytes + 3 * 4) * capacity);
            CHECK(l.positions % 4 == 0 && l.tokens % 4 == 0 && l.logprobs % 4 == 0);
            std::vector<unsigned char> block(l.bytes, 0xEE);
            std::vector<int> owner(l.bytes, -1);
            bool inside = true;
            auto mark = [&](std::size_t offset, std::size_t bytes, int tag) {
                if (offset > l.bytes || bytes > l.bytes - offset) { inside = false; return; }
                for (std::size_t i = 0; i < bytes; ++i) {
                    CHECK(owner[offset + i] == -1);
                    owner[offset + i] = tag;
                    block[offset + i] = static_cast<unsigned char>(tag);
                }
            };
            for (std::size_t r = 0; r < capacity; ++r) {
                mark(l.configs + r * config_bytes, config_bytes, int(4 * r + 0) & 0x7F);
                mark(l.positions + r * 4, 4, int(4 * r + 1) & 0x7F);
                mark(l.tokens + r * 4, 4, int(4 * r + 2) & 0x7F);
                mark(l.logprobs + r * 4, 4, int(4 * r + 3) & 0x7F);
            }
            CHECK(inside);
            CHECK(std::find(owner.begin(), owner.end(), -1) == owner.end());  // no gap, nothing unused
        }
    }
    CHECK(bf::rows_need_allocation(false, 0, 4));
    CHECK(bf::rows_need_allocation(false, 8, 4));   // no block yet, whatever the recorded capacity
    CHECK(bf::rows_need_allocation(true, 3, 4));    // a block for fewer rows
    CHECK(!bf::rows_need_allocation(true, 4, 4));   // one for exactly this many: reused
    CHECK(!bf::rows_need_allocation(true, 8, 4));
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "switch") == 0) {
        std::printf("%d\n", int(bf::enabled()));
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "eligible") == 0) {
        for (unsigned bits = 0; bits < (1U << 10); ++bits) {
            bf::Candidate c;
            bool* f[] = {&c.plain_backend, &c.adapters_enabled, &c.at_end, &c.target_only, &c.vision,
                         &c.decision, &c.scores, &c.constraint, &c.gpu_prefix, &c.mtp_bridge};
            for (unsigned i = 0; i < 10; ++i) { *f[i] = ((bits >> i) & 1U) != 0; }
            std::printf("%u %d\n", bits, int(bf::eligible(c)));
        }
        std::printf("saved %llu %llu %llu\n", bf::head_bytes_saved(0, 7), bf::head_bytes_saved(1, 7),
                    bf::head_bytes_saved(10, 7));
        return 0;
    }
    candidate_tests();
    select_tests();
    gather_tests();
    layout_tests();
    std::printf("failures %d\n", failures);
    return failures == 0 ? 0 : 1;
}
