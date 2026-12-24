// Fork-owned (ledger T125). Batched finish of staged prompts whose last chunk has run.
//
// A mixed round never samples a prompt's first token (launch_mixed_round stages every segment
// with `.finalize = false`): a prompt whose last chunk ran waits for its zero-suffix step, which
// the executor runs as a unit of its own (concurrent_executor.h, staged_prompt_at_end ->
// run_prefill_step), one prompt per worker iteration. Each such step projects one column through
// the whole LM head (sample_from_hidden: logits_from_hidden over [hidden, 1], so the head's
// vocab x hidden weights are read once per prompt), samples it, copies the token to the host and
// synchronises the device. When several prompts end in the same round, their heads are read once
// each and the device is synchronised once each.
//
// SUROGATE_FORK_SERVE_BATCHED_FINISH=1 finishes every such prompt that qualifies (eligible below)
// in one step when at least two do: their tail hiddens are gathered into the ordinary round's
// hidden frame, one head GEMM over the n columns writes the logits, one sampler launch draws each
// row with its own lane's sampling config (the counter-based RNG key is the row's seed, position
// and purpose, independent of the row index, api/ops/sampling.h), sampled_logprob gives each row
// its log-probability, the tokens and log-probabilities come back in one copy each, and the
// device is synchronised once. The per-request bookkeeping is the zero-suffix step's
// (program_impl.h, advance_prefill after the sync), done for each lane in order. The rest keep the
// one-prompt step. Unset or any other value: upstream, one step per prompt. Read once per process.
//
// Results are within tolerance, not bit-identical: the head GEMM over n columns can take another
// kernel than the one-column GEMV (ops::linear routes by token count), so a logit can differ in
// its last bits, and a greedy or sampled token can change where two candidates nearly tie. The
// sampler's draw for a row is otherwise the same (same config, position, purpose and key).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace surogate_fork::batched_finish {

inline constexpr const char* kSwitch = "SUROGATE_FORK_SERVE_BATCHED_FINISH";

inline bool enabled_for(const char* raw) noexcept { return raw != nullptr && std::strcmp(raw, "1") == 0; }

/// The switch, read once.
inline bool enabled() {
    static const bool value = enabled_for(std::getenv(kSwitch));
    return value;
}

/// What a staged prompt at its end must be for the batched step: the zero-suffix step's plain
/// case. Every exclusion is a branch of that step the batched one does not reproduce.
struct Candidate {
    bool plain_backend    = false;  // no draft head (MTP, DFlash) and not a pipeline stage
    bool adapters_enabled = false;  // the engine carries LoRA (its rounds pick adapter routes)
    bool at_end           = false;  // cursor == prompt_tokens, tail hidden valid
    bool target_only      = false;  // a readout
    bool vision           = false;  // an image prompt
    bool decision         = false;  // next-token candidates (a decision's first token)
    bool scores           = false;  // top or prompt logprobs (the logprob observer)
    bool constraint       = false;  // a grammar mask
    bool gpu_prefix       = false;  // a GPU-prefix readout or save
    bool mtp_bridge       = false;  // an MTP bridge still pending
};

inline bool eligible(const Candidate& c) noexcept {
    return c.plain_backend && !c.adapters_enabled && c.at_end && !c.target_only && !c.vision && !c.decision &&
           !c.scores && !c.constraint && !c.gpu_prefix && !c.mtp_bridge;
}

/// The Candidate of one staged prompt (ProgramImplCore::batched_finish_eligible): the request's own
/// fields, read the way the zero-suffix step branches on them. `plain_backend` and
/// `adapters_enabled` are the engine's; `no_bridge` is MtpBridgeMode::None. The request must be
/// Prefilling with a staged prefill (the caller checks).
template <class Request, class Sequence, class Bridge>
Candidate candidate_of(const Request& request, const Sequence& sequence, bool plain_backend, bool adapters_enabled,
                       Bridge no_bridge) {
    const auto& staged = *request.prefill;
    Candidate c;
    c.plain_backend    = plain_backend;
    c.adapters_enabled = adapters_enabled;
    c.at_end           = staged.cursor == staged.prompt_tokens && sequence.tail_hidden_valid &&
                         sequence.tail_hidden.data != nullptr;
    c.target_only      = request.target_only;
    c.vision           = staged.vision != nullptr || static_cast<bool>(staged.vision_plan);
    c.decision         = !request.next_token_candidates.empty();
    c.scores           = request.top_logprobs >= 0 || request.prompt_logprobs >= 0;
    c.constraint       = request.constraint != nullptr;
    c.gpu_prefix       = request.gpu_prefix != nullptr || request.save_gpu_prefix != nullptr;
    c.mtp_bridge       = staged.prepare_mtp || staged.mtp_bridge != no_bridge;
    return c;
}

/// The lanes one batched step finishes: the eligible ones among `lanes`, each once, in the order
/// given, at most `capacity` (the round's hidden frame columns). Fewer than two: none (a lone
/// prompt keeps upstream's step and its one-column head route).
template <class Eligible>
void select_lanes(std::span<const std::uint32_t> lanes, std::size_t capacity, Eligible&& eligible,
                  std::vector<std::uint32_t>& finished) {
    finished.clear();
    for (const std::uint32_t lane : lanes) {
        if (finished.size() == capacity) { break; }
        if (eligible(lane) && std::find(finished.begin(), finished.end(), lane) == finished.end()) {
            finished.push_back(lane);
        }
    }
    if (finished.size() < 2) { finished.clear(); }
}

/// One device-to-device copy of the gather.
struct Copy {
    void* dst       = nullptr;
    const void* src = nullptr;
    std::size_t bytes = 0;
};

/// What the gather reads for one lane: its tail hidden (one column) and its prompt length.
struct LaneRow {
    const void* tail_hidden = nullptr;
    std::size_t tail_bytes  = 0;
    std::uint32_t prompt_tokens = 0;
};

/// The gather for `finished` (row r is lane finished[r]): row r's tail hidden into column r of the
/// hidden frame (`hidden` + r x `hidden_stride`, `column_bytes` each), lane finished[r]'s sampling
/// config (`config_table` + lane x `config_stride`) into `configs` + r x `config_bytes`, and the
/// sampler position of row r, the prompt length: the absolute position sample_from_hidden draws
/// the first token at. Throws when a tail hidden is not one column of the frame or a position does
/// not fit an int32.
template <class RowOf>
void plan_rows(std::span<const std::uint32_t> finished, RowOf&& row_of, void* hidden, std::size_t hidden_stride,
               std::size_t column_bytes, const void* config_table, std::size_t config_stride, void* configs,
               std::size_t config_bytes, std::vector<Copy>& copies, std::vector<std::int32_t>& positions) {
    copies.clear();
    positions.clear();
    copies.reserve(2 * finished.size());
    positions.reserve(finished.size());
    for (std::size_t r = 0; r < finished.size(); ++r) {
        const std::uint32_t lane = finished[r];
        const LaneRow row = row_of(lane);
        if (row.tail_bytes != column_bytes || row.tail_hidden == nullptr) {
            throw std::logic_error("batched finish: tail hidden does not match the round's hidden frame");
        }
        if (row.prompt_tokens > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
            throw std::logic_error("batched finish: sample position does not fit an int32");
        }
        copies.push_back({static_cast<std::byte*>(hidden) + r * hidden_stride, row.tail_hidden, column_bytes});
        copies.push_back({static_cast<std::byte*>(configs) + r * config_bytes,
                          static_cast<const std::byte*>(config_table) + static_cast<std::size_t>(lane) * config_stride,
                          config_bytes});
        positions.push_back(static_cast<std::int32_t>(row.prompt_tokens));
    }
}

/// The step's own row buffer (one cudaMalloc block, outside the ordinary round's workspace): the
/// gathered sampling configs (`config_bytes` each), then the sampler positions and the sampled
/// tokens (one int32 each), then the log-probabilities (one float each), `capacity` rows of each.
/// Byte offsets from the block's start and the block's size.
struct RowLayout {
    std::size_t configs   = 0;
    std::size_t positions = 0;
    std::size_t tokens    = 0;
    std::size_t logprobs  = 0;
    std::size_t bytes     = 0;
};

inline constexpr RowLayout row_layout(std::size_t capacity, std::size_t config_bytes) noexcept {
    RowLayout l;
    l.configs   = 0;
    l.positions = config_bytes * capacity;
    l.tokens    = l.positions + sizeof(std::int32_t) * capacity;
    l.logprobs  = l.tokens + sizeof(std::int32_t) * capacity;
    l.bytes     = l.logprobs + sizeof(float) * capacity;
    return l;
}

/// Whether the row buffer must be (re)allocated for `capacity` rows: none yet, or one for fewer.
inline constexpr bool rows_need_allocation(bool have_rows, std::size_t have_capacity, std::size_t capacity) noexcept {
    return !have_rows || have_capacity < capacity;
}

/// Row r's results for lane finished[r]: one token and one log-probability, viewed in place.
template <class Token, class Emit>
void for_each_result(std::span<const std::uint32_t> finished, std::span<const Token> tokens,
                     std::span<const float> logprobs, Emit&& emit) {
    if (tokens.size() < finished.size() || logprobs.size() < finished.size()) {
        throw std::logic_error("batched finish: fewer sampled rows than finished lanes");
    }
    for (std::size_t r = 0; r < finished.size(); ++r) {
        emit(r, finished[r], tokens.subspan(r, 1), logprobs.subspan(r, 1));
    }
}

/// Head bytes the batch saves against one step per prompt (n prompts, one head of `head_bytes`).
inline unsigned long long head_bytes_saved(unsigned n, unsigned long long head_bytes) noexcept {
    return n > 1 ? static_cast<unsigned long long>(n - 1) * head_bytes : 0ULL;
}

}  // namespace surogate_fork::batched_finish
