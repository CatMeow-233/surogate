// Fork-owned (ledger T126). A static backlog rule for the prompt tokens of a mixed round.
//
// Upstream gives every mixed round the whole configured window: launch_mixed_round's
// `mixed_chunk_cap` is --max-num-batched-tokens (`prefill_chunk`) minus the round's decode
// columns, and the staged prompts draw from it in turn (#80). The window is one number for two
// jobs: a large one prefills a burst of waiting prompts in fewer rounds (time to first token),
// a small one keeps every round, and so every running reply's next token, short (time per output
// token). The serve roadmap (R11) traces the closed-loop TTFT gap against vLLM to this budget
// (32 users x 2048-token prompts: TTFT = L - 15 tau, tau 39 ms at 2048 tokens a round where vLLM's
// ~57 ms implies ~3.2k) and asks for a static rule, because the adaptive controllers in the
// literature lost or were simulated only.
//
// SUROGATE_FORK_SERVE_ROUND_BUDGET=backlog: a round takes the configured window only while the
// staged prompts still have at least BACKLOG tokens to prefill (SUROGATE_FORK_SERVE_ROUND_BUDGET_
// BACKLOG, default twice the window), and at most BASE tokens otherwise (SUROGATE_FORK_SERVE_
// ROUND_BUDGET_BASE, default half the window), but never less than the round's decode rows plus
// 128 (capped at the window), so a BASE at or below the decode rows still leaves the prompts a share. Run it with a larger --max-num-batched-tokens
// than the one it replaces (4096 with BASE 2048 against a fixed 2048): the activation workspace
// and the mixed-round graphs are planned for the configured window, so that is the memory cost,
// and BASE keeps the rounds of a quiet engine where the fixed 2048 had them (the lone-prompt mixed
// graph included: its chunk cap is taken from the round's window, graph_chunk_cap). Unset, "fixed" or
// anything else: upstream, every round the whole window. Read once per process. Off under
// --batch-invariant (its fixed cuts) and on pipeline stages (every stage must cut alike).
//
// Results differ (tolerance): a prompt is cut into other chunks, so its recurrent state and GEMM
// shapes differ from the fixed window's and greedy tokens can change at near-ties, as for any
// change of --max-num-batched-tokens; scheduling (which prompt finishes in which round) changes.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace surogate_fork::round_budget {

inline constexpr const char* kSwitch  = "SUROGATE_FORK_SERVE_ROUND_BUDGET";
inline constexpr const char* kBase    = "SUROGATE_FORK_SERVE_ROUND_BUDGET_BASE";
inline constexpr const char* kBacklog = "SUROGATE_FORK_SERVE_ROUND_BUDGET_BACKLOG";

struct Policy {
    bool backlog          = false;
    std::uint32_t base    = 0;  // 0: half the window
    std::uint32_t backlog_tokens = 0;  // 0: twice the window
};

inline std::uint32_t parse_tokens(const char* raw) noexcept {
    if (raw == nullptr || *raw == '\0') { return 0; }
    char* end = nullptr;
    const unsigned long value = std::strtoul(raw, &end, 10);
    if (end == raw || *end != '\0' || value > 0xFFFFFFFFUL) { return 0; }
    return static_cast<std::uint32_t>(value);
}

inline Policy parse(const char* mode, const char* base, const char* backlog) noexcept {
    Policy p;
    p.backlog        = mode != nullptr && std::strcmp(mode, "backlog") == 0;
    p.base           = parse_tokens(base);
    p.backlog_tokens = parse_tokens(backlog);
    return p;
}

inline const Policy& policy() {
    static const Policy value = parse(std::getenv(kSwitch), std::getenv(kBase), std::getenv(kBacklog));
    return value;
}

/// The prompt share a round with decode rows keeps under the backlog rule: the graph ladder's step.
inline constexpr std::uint32_t kPromptFloor = 128;

/// The prompt-token window of a round: `window` (the configured --max-num-batched-tokens) under
/// the fixed policy; under the backlog rule the whole window while the staged prompts have at
/// least the threshold left to prefill, otherwise at most the base -- but, in a round with
/// `decode_columns` decode rows, never less than those rows plus kPromptFloor prompt tokens: a
/// BASE at or below the decode rows would otherwise leave the prompts launch_mixed_round's
/// one-token fallback cap (and no lone-prompt graph), a staged prompt advancing one token a round.
/// So such a round holds max(BASE, decode rows + 128) tokens, capped at the window. Never above
/// the window, never below one token.
inline std::uint32_t window_for(const Policy& p, std::uint32_t window, std::uint64_t staged_backlog,
                                std::uint32_t decode_columns = 0) noexcept {
    if (!p.backlog || window == 0) { return window; }
    const std::uint32_t base = std::clamp<std::uint32_t>(p.base != 0 ? p.base : window / 2, 1U, window);
    const std::uint64_t threshold =
        p.backlog_tokens != 0 ? p.backlog_tokens : 2ULL * static_cast<std::uint64_t>(window);
    if (staged_backlog >= threshold) { return window; }
    if (decode_columns == 0) { return base; }
    const std::uint64_t floor = std::uint64_t{decode_columns} + kPromptFloor;
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(window, std::max<std::uint64_t>(base, floor)));
}

/// The hook's call: upstream's window unless the rule is on and the program may vary its cuts.
inline std::uint32_t window_for(std::uint32_t window, std::uint64_t staged_backlog, std::uint32_t decode_columns,
                                bool fixed_cuts) {
    return fixed_cuts ? window : window_for(policy(), window, staged_backlog, decode_columns);
}

/// The prompt tokens the staged prompts still have to prefill: each one's prompt length less its
/// cursor (`prompt_tokens_left(lane)`), summed over the lanes the round stages.
template <class Lanes, class Left>
inline std::uint64_t staged_backlog(const Lanes& lanes, Left&& prompt_tokens_left) {
    std::uint64_t total = 0;
    for (const auto lane : lanes) { total += prompt_tokens_left(lane); }
    return total;
}

/// The largest chunk the lone-prompt mixed graph may take in a round with `batch_bucket` decode
/// rows: the round's window less the bucket, rounded down to the graph ladder's 128-token step
/// (the replay rounds the chunk up to it inside the window). Upstream computes this from the
/// configured window; computed from the round's window it keeps the graph's chunk inside the
/// backlog rule's BASE, and under the fixed policy (round_window == the configured window) it is
/// upstream's number.
inline std::uint32_t graph_chunk_cap(std::uint32_t round_window, std::uint32_t batch_bucket) noexcept {
    return round_window > batch_bucket ? ((round_window - batch_bucket) / 128U) * 128U : 0U;
}

}  // namespace surogate_fork::round_budget
