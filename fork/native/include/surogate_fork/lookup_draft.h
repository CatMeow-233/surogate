// Fork-owned (ledger T78). Lookup drafting for the serve engine's MTP round: draft tokens copied
// from the text the sequence already holds (its prompt and its output), offered to the verify in
// place of, or as an extension of, the MTP head's own drafts.
//
// Where it plugs in. launch_mtp_round (family/impl/runtime/program_impl.h) fills each lane's row of
// the round's host ingress with `current_drafts` and `current_extents`; until now those were the
// head's proposal from the previous round (SequenceState::mtp_drafts, mtp_draft_count). With the
// switch on, Drafter::choose writes the row's drafts instead, and consume_mtp_round hands the
// round's licensed tokens back to Drafter::observe. Nothing on the device changes: the same graph
// runs with the same width (--draft-tokens + 1 columns), so a round costs what it cost before and
// the only effect is which tokens the verify columns carry.
//
// Why the state stays consistent (checked in the code, see fork/docs/performance.md, T78):
// - The target verifies whatever the columns carry and licenses the accepted prefix plus one
//   token (speculative_accept_greedy_drafts: argmax equality at temperature 0; at temperature > 0
//   accept with probability p(d) and resample from p without d on a reject, which is exact for
//   any draft that is a function of the history alone, as these are). Grammar masks are filled
//   from the drafts the round carries (SpeculativeConstraintRound::enqueue), the recurrent state
//   folds only accepted columns (ReplaySSM records), and rejected columns' KV is overwritten.
// - The MTP head never reads the round's drafts. Its cache is rewritten over the licensed columns
//   from (target hidden, licensed token) pairs (mtp_prepare_next_round's alignment ids, then
//   mtp_forward_decode_batch), and its next proposal starts from that aligned state, so its KV and
//   its proposal are the same whichever drafts were verified, as they already are after a
//   rejected head draft.
// - Pipeline stages each build their own ingress from the same host state, and the stages
//   without the head would not see the substitution; the hook is therefore off on a pipeline
//   stage (ProgramImplCore::pipeline_stage()).
//
// The suffix index. Per lane, two hash tables of 2^table_log2 slots map the hash of the n tokens
// ending at ledger position t to t + 1 (0 is an empty slot), one for n = long_match and one for
// n = min_match. Each ledger token is inserted once (constant work per token: two hashes of at
// most long_match tokens), the most recent occurrence wins a slot, and a lookup verifies the
// tokens before trusting a slot, so a hash collision costs a missed draft, never a wrong one
// (and a wrong draft costs only acceptance: verification is exact). The ledger itself is the
// token store, so the index holds only positions: 2 * 4 * 2^table_log2 bytes per lane (2 MiB at
// the default 18), for at most `lanes` lanes at once, and parse() lowers `lanes` so that the pool
// stays within kMaxPoolBytes. A ledger that shrank or changed under the index (a rewind, a lane
// handed to another sequence, a prefix-cache fork) is detected by its length, the last token
// ingested and a hash of its first 16 tokens, and the index is rebuilt.
//
// The lane pool. A lane takes a free slot, or the slot of a lane that ran no round in the whole
// previous round (its sequence ended or it went idle); its index is then built from its ledger
// once. A lane that finds every slot held by lanes of the previous or the current round gets the
// head's drafts unchanged for that round (counted as `no slot`), so with more wide lanes than
// `lanes` the pool keeps a stable set and never evicts a lane it will need again: an index is
// rebuilt only when its lane changes sequence, rewinds, or comes back after a full idle round.
// An allocation failure of a new slot is treated the same way (the head's drafts), never thrown.
//
// The choice per round, with m head drafts and q lookup drafts (q <= --draft-tokens):
// - q = 0: the head's drafts, unchanged (fall-back; with m = 0 too, a plain one-column round).
// - m = 0, or the two agree on their common prefix: the longer of the two (lookup extends the
//   head or the head extends lookup, never a loss).
// - they differ first at column i: the source with the higher recent rate of being right at the
//   first differing column (an exponential average over this lane's earlier rounds; ties go to
//   lookup; the averages carry over to the next sequence on the lane). After the verify, the licensed token at column i tells which of the two was right
//   whichever was verified, so both averages learn from every such round.
// The number of drafts is not trimmed below what the chosen source offers. At temperature 0 a
// shorter row saves nothing: the graph width is fixed by --draft-tokens and the greedy accept
// stops at the extent anyway. At temperature > 0 the sampling kernels skip columns past a row's
// extent (speculative_sampling_partial_topk_kernel, ..._group_finalize_kernel), so a shorter row
// would save sampling work there; trimming by recent acceptance is not built (it needs a
// measurement on the card first).
//
// `window` passed to choose() is the row's final limit (the caller's draft window, budget and
// context clamps), so the choice is made on the drafts the verify will really carry and the
// trace counts drafts that were verified, not proposed.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <span>
#include <vector>

namespace surogate_fork::lookup_draft {

inline constexpr std::uint32_t kMaxDrafts = 8;    // >= family::kMtpDecodeMaximumDrafts (5)
inline constexpr std::uint32_t kHeadTokens = 16;  // the ledger prefix whose hash detects a new sequence
inline constexpr std::size_t kMaxPoolBytes = std::size_t{256} << 20;  // host bytes of all lanes' tables

struct Config {
    bool enabled = false;
    std::uint32_t min_match = 3;    // shortest suffix that may propose
    std::uint32_t long_match = 8;   // longer suffix looked up first; 0 turns the second table off
    std::uint32_t table_log2 = 18;  // slots per table
    std::uint32_t lanes = 4;        // lanes whose index is kept at once
    bool trace = false;
    bool lanes_lowered = false;  // parse() lowered `lanes` to keep the pool within kMaxPoolBytes
    bool long_dropped = false;   // parse() turned the long table off: long_match was not above min_match
};

/// Host bytes of one lane's tables under `config`.
inline std::size_t lane_bytes(const Config& config) noexcept {
    return (std::size_t{config.long_match != 0 ? 2U : 1U} << config.table_log2) * sizeof(std::uint32_t);
}

/// An unsigned integer in [low, high], or `fallback` for unset or malformed text.
inline std::uint32_t
parse_bounded(const char* value, std::uint32_t low, std::uint32_t high, std::uint32_t fallback) noexcept {
    if (value == nullptr || *value == '\0') {
        return fallback;
    }
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0' || parsed < low || parsed > high) {
        return fallback;
    }
    return static_cast<std::uint32_t>(parsed);
}

/// The configuration from the six variables' text (null = unset). Pure, for the host tests.
inline Config parse(const char* enabled,
                    const char* min_match,
                    const char* long_match,
                    const char* table_log2,
                    const char* lanes,
                    const char* trace) noexcept {
    Config c;
    c.enabled = enabled != nullptr && std::strcmp(enabled, "1") == 0;
    c.min_match = parse_bounded(min_match, 1, 64, c.min_match);
    c.long_match = parse_bounded(long_match, 0, 64, c.long_match);
    // A long suffix not longer than the short one turns the second table off (whether it was given
    // or is the default 8 with _MIN_MATCH >= 8); there is no fallback to the default here.
    if (c.long_match != 0 && c.long_match <= c.min_match) {
        c.long_match = 0;
        c.long_dropped = true;
    }
    c.table_log2 = parse_bounded(table_log2, 10, 24, c.table_log2);
    c.lanes = parse_bounded(lanes, 1, 1024, c.lanes);
    const std::size_t fit = std::max<std::size_t>(1, kMaxPoolBytes / lane_bytes(c));
    if (c.lanes > fit) {
        c.lanes = static_cast<std::uint32_t>(fit);
        c.lanes_lowered = true;
    }
    c.trace = trace != nullptr && std::strcmp(trace, "1") == 0;
    return c;
}

/// SUROGATE_FORK_SERVE_LOOKUP_DRAFT=1 turns it on; _MIN_MATCH, _LONG_MATCH, _TABLE_LOG2, _LANES and
/// _TRACE=1 tune it. Read once per process.
inline const Config& configured() {
    static const Config config = parse(std::getenv("SUROGATE_FORK_SERVE_LOOKUP_DRAFT"),
                                       std::getenv("SUROGATE_FORK_SERVE_LOOKUP_DRAFT_MIN_MATCH"),
                                       std::getenv("SUROGATE_FORK_SERVE_LOOKUP_DRAFT_LONG_MATCH"),
                                       std::getenv("SUROGATE_FORK_SERVE_LOOKUP_DRAFT_TABLE_LOG2"),
                                       std::getenv("SUROGATE_FORK_SERVE_LOOKUP_DRAFT_LANES"),
                                       std::getenv("SUROGATE_FORK_SERVE_LOOKUP_DRAFT_TRACE"));
    return config;
}

/// Hash of the n tokens ending at `end` (inclusive), salted by n.
template <class Token>
inline std::uint64_t ngram_hash(const Token* tokens, std::uint32_t end, std::uint32_t n) noexcept {
    std::uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<std::uint64_t>(n) * 0xBF58476D1CE4E5B9ULL);
    for (std::uint32_t i = 0; i < n; ++i) {
        h ^= static_cast<std::uint32_t>(tokens[end + 1 - n + i]);
        h *= 0x100000001B3ULL;
        h ^= h >> 29;
    }
    h *= 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}

/// One lane's suffix index over its ledger.
template <class Token>
class Index {
public:
    Index() = default;
    explicit Index(const Config& config) {
        configure(config);
    }

    void configure(const Config& config) {
        orders_[0] = config.long_match;
        orders_[1] = config.min_match;
        shift_ = 64U - config.table_log2;
        for (auto& table : tables_) {
            table.clear();
        }
        tables_[1].assign(std::size_t{1} << config.table_log2, 0U);
        if (orders_[0] != 0) {
            tables_[0].assign(std::size_t{1} << config.table_log2, 0U);
        }
        reset();
    }

    void reset() {
        for (auto& table : tables_) {
            std::fill(table.begin(), table.end(), 0U);
        }
        ingested_ = 0;
        head_len_ = 0;
        head_hash_ = 0;
        last_token_ = 0;
        rebuilds_ += 1;
    }

    /// Bring the index up to `ledger` (every position but the last is inserted, so a lookup of the
    /// suffix that ends at the last token finds only earlier occurrences). Rebuilds if the ledger is
    /// not the one it indexed. Returns the number of positions inserted.
    std::uint32_t sync(std::span<const Token> ledger) {
        const auto length = static_cast<std::uint32_t>(ledger.size());
        if (length == 0) {
            if (ingested_ != 0 || head_len_ != 0) {
                reset();
            }
            return 0;
        }
        const std::uint32_t target = length - 1;
        bool stale = ingested_ > target || length < head_len_;
        if (!stale && ingested_ > 0 && ledger[ingested_ - 1] != last_token_) {
            stale = true;
        }
        if (!stale && head_len_ > 0 && head_hash(ledger.data(), head_len_) != head_hash_) {
            stale = true;
        }
        if (stale) {
            reset();
        }
        if (head_len_ == 0) {
            head_len_ = std::min(length, kHeadTokens);
            head_hash_ = head_hash(ledger.data(), head_len_);
        }
        const std::uint32_t inserted = target - ingested_;
        for (std::uint32_t t = ingested_; t < target; ++t) {
            for (std::size_t o = 0; o < 2; ++o) {
                const std::uint32_t n = orders_[o];
                if (n == 0 || t + 1 < n) {
                    continue;
                }
                tables_[o][ngram_hash(ledger.data(), t, n) >> shift_] = t + 1;
            }
        }
        ingested_ = target;
        if (target > 0) {
            last_token_ = ledger[target - 1];
        }
        return inserted;
    }

    struct Match {
        std::uint32_t count = 0;     // drafts written
        std::uint32_t order = 0;     // the suffix length that matched (0: none)
        std::uint32_t position = 0;  // ledger position where the matched occurrence ends
    };

    /// The continuation of the most recent earlier occurrence of the ledger's suffix, longest
    /// order first, at most `limit` tokens, stopping before the first token outside
    /// [0, token_domain). Call after sync on the same ledger.
    Match find(std::span<const Token> ledger, std::uint32_t limit, std::int32_t token_domain, Token* out) const {
        Match m;
        const auto length = static_cast<std::uint32_t>(ledger.size());
        if (length < 2 || limit == 0 || ingested_ + 1 != length) {
            return m;
        }
        const std::uint32_t last = length - 1;
        for (std::size_t o = 0; o < 2; ++o) {
            const std::uint32_t n = orders_[o];
            if (n == 0 || length < n + 1) {
                continue;
            }
            const std::uint32_t slot = tables_[o][ngram_hash(ledger.data(), last, n) >> shift_];
            if (slot == 0) {
                continue;
            }
            const std::uint32_t p = slot - 1;
            if (p >= last || p + 1 < n) {
                continue;
            }
            if (!std::equal(ledger.begin() + (p + 1 - n), ledger.begin() + (p + 1), ledger.begin() + (last + 1 - n))) {
                continue;  // a collision: another n-gram owns the slot
            }
            const std::uint32_t available = last - p;
            std::uint32_t count = 0;
            while (count < std::min(limit, available)) {
                const Token token = ledger[p + 1 + count];
                if (token < 0 || token >= token_domain) {
                    break;
                }
                out[count++] = token;
            }
            if (count == 0) {
                continue;
            }
            m.count = count;
            m.order = n;
            m.position = p;
            return m;
        }
        return m;
    }

    [[nodiscard]] std::uint32_t ingested() const noexcept {
        return ingested_;
    }
    [[nodiscard]] std::uint64_t rebuilds() const noexcept {
        return rebuilds_;
    }
    [[nodiscard]] std::size_t table_bytes() const noexcept {
        return (tables_[0].size() + tables_[1].size()) * sizeof(std::uint32_t);
    }

private:
    static std::uint64_t head_hash(const Token* tokens, std::uint32_t n) noexcept {
        return ngram_hash(tokens, n - 1, n);
    }

    std::array<std::uint32_t, 2> orders_{};
    std::array<std::vector<std::uint32_t>, 2> tables_{};
    std::uint32_t shift_ = 46;
    std::uint32_t ingested_ = 0;
    std::uint32_t head_len_ = 0;
    std::uint64_t head_hash_ = 0;
    Token last_token_{};
    std::uint64_t rebuilds_ = 0;
};

enum class Source : std::uint8_t {
    None,
    Head,
    Lookup,
    Agree
};

struct Stats {
    std::uint64_t rounds = 0;          // rounds choose() was asked about
    std::uint64_t observed = 0;        // rounds observe() saw
    std::uint64_t head_only = 0;       // no lookup match: the head's drafts
    std::uint64_t lookup_only = 0;     // lookup drafts where the head had none
    std::uint64_t agree = 0;           // the two agreed on their common prefix
    std::uint64_t diverged = 0;        // they differed; one was chosen
    std::uint64_t chose_lookup = 0;    // ... and it was lookup
    std::uint64_t learned = 0;         // differing rounds whose verify reached the first difference
    std::uint64_t lookup_right = 0;    // ... where lookup's token was the licensed one
    std::uint64_t head_right = 0;      // ... where the head's was
    std::uint64_t drafted = 0;         // drafts handed to the verify
    std::uint64_t accepted = 0;        // drafts it accepted
    std::uint64_t lookup_drafted = 0;  // of those, in rounds whose drafts came from lookup
    std::uint64_t lookup_accepted = 0;
    std::uint64_t ingested = 0;  // ledger positions inserted into an index
    std::uint64_t no_slot = 0;   // rounds of a lane that found no index slot: the head's drafts
    std::uint64_t rebuilds = 0;  // indexes built from position 0 (new slot, eviction, stale ledger)
};

/// The per-engine drafter: an index per recently used lane and the per-lane choice.
template <class Token>
class Drafter {
public:
    explicit Drafter(const Config& config = configured())
        : config_(config) {
        if (config_.enabled) {
            char suffixes[96];
            if (config_.long_match != 0) {
                std::snprintf(suffixes, sizeof suffixes, "suffixes of %u tokens, then %u", config_.long_match,
                              config_.min_match);
            } else {
                std::snprintf(suffixes, sizeof suffixes, "suffixes of %u tokens, long table off%s", config_.min_match,
                              config_.long_dropped ? " (_LONG_MATCH not above _MIN_MATCH)" : "");
            }
            std::fprintf(stderr,
                         "lookup draft (ledger T78): on; %s; %u lanes indexed at once, %zu KiB each%s\n",
                         suffixes,
                         config_.lanes,
                         lane_bytes(config_) / 1024,
                         config_.lanes_lowered ? " (lanes lowered to keep the tables within 256 MiB)" : "");
        }
    }
    Drafter(const Drafter&) = delete;
    Drafter& operator=(const Drafter&) = delete;
    ~Drafter() {
        if (config_.enabled && config_.trace) {
            print("final");
        }
    }

    [[nodiscard]] bool enabled() const noexcept {
        return config_.enabled;
    }
    [[nodiscard]] const Stats& stats() const noexcept {
        return stats_;
    }
    [[nodiscard]] const Config& config() const noexcept {
        return config_;
    }

    /// The drafts for `lane`'s next verify, written to `out[0, window)`; returns how many. `row` is
    /// the lane's row in the round (row 0 starts a new round, for the lane pool). `window` is the
    /// row's final limit (draft window, budget and context already applied). `head` is the MTP
    /// head's proposal.
    std::uint32_t choose(std::uint32_t lane,
                         std::size_t row,
                         std::span<const Token> ledger,
                         std::span<const Token> head,
                         std::uint32_t window,
                         std::int32_t token_domain,
                         Token* out) {
        window = std::min(window, kMaxDrafts);
        const auto m = static_cast<std::uint32_t>(std::min<std::size_t>(head.size(), window));
        if (row == 0) {
            round_ += 1;
        }
        stats_.rounds += 1;
        LaneState* slot = lane_state(lane);
        if (slot == nullptr) {
            std::copy_n(head.begin(), m, out);
            stats_.no_slot += 1;
            return m;
        }
        LaneState& state = *slot;
        state.pending = Pending{};
        const std::uint64_t rebuilds_before = state.index.rebuilds();
        stats_.ingested += state.index.sync(ledger);
        stats_.rebuilds += state.index.rebuilds() - rebuilds_before;
        std::array<Token, kMaxDrafts> lookup{};
        const auto match = state.index.find(ledger, window, token_domain, lookup.data());
        const std::uint32_t q = match.count;
        std::uint32_t count = 0;
        Source source = Source::Head;
        if (q == 0) {
            std::copy_n(head.begin(), m, out);
            count = m;
            stats_.head_only += 1;
        } else if (m == 0) {
            std::copy_n(lookup.begin(), q, out);
            count = q;
            source = Source::Lookup;
            state.pending.lookup_used = true;
            stats_.lookup_only += 1;
        } else {
            std::uint32_t i = 0;
            while (i < std::min(m, q) && lookup[i] == head[i]) {
                ++i;
            }
            if (i == std::min(m, q)) {
                if (q > m) {
                    std::copy_n(lookup.begin(), q, out);
                    count = q;
                    state.pending.lookup_used = true;
                } else {
                    std::copy_n(head.begin(), m, out);
                    count = m;
                }
                source = Source::Agree;
                stats_.agree += 1;
            } else {
                stats_.diverged += 1;
                const bool take_lookup = state.lookup_rate >= state.head_rate;
                if (take_lookup) {
                    std::copy_n(lookup.begin(), q, out);
                    count = q;
                    source = Source::Lookup;
                    state.pending.lookup_used = true;
                    stats_.chose_lookup += 1;
                } else {
                    std::copy_n(head.begin(), m, out);
                    count = m;
                }
                state.pending.diverge_at = static_cast<std::int32_t>(i);
                state.pending.lookup_token = lookup[i];
                state.pending.head_token = head[i];
            }
        }
        state.pending.source = source;
        state.pending.count = count;
        return count;
    }

    /// The verify's outcome for the round choose() was last asked about on this lane: the licensed
    /// tokens (accepted drafts, then the target's own) and how many drafts were accepted.
    void observe(std::uint32_t lane, std::span<const Token> licensed, std::int32_t accepted) {
        LaneState* state = find_lane(lane);
        if (state == nullptr || state->pending.source == Source::None) {
            return;
        }
        const Pending pending = state->pending;
        state->pending = Pending{};
        stats_.observed += 1;
        const auto taken = static_cast<std::uint32_t>(std::max(accepted, 0));
        stats_.drafted += pending.count;
        stats_.accepted += taken;
        if (pending.lookup_used) {
            stats_.lookup_drafted += pending.count;
            stats_.lookup_accepted += taken;
        }
        if (pending.diverge_at >= 0 && static_cast<std::size_t>(pending.diverge_at) < licensed.size()) {
            const Token target = licensed[static_cast<std::size_t>(pending.diverge_at)];
            const bool lookup_right = target == pending.lookup_token;
            const bool head_right = target == pending.head_token;
            stats_.learned += 1;
            stats_.lookup_right += lookup_right ? 1 : 0;
            stats_.head_right += head_right ? 1 : 0;
            state->lookup_rate += kRateWeight * ((lookup_right ? 1.0 : 0.0) - state->lookup_rate);
            state->head_rate += kRateWeight * ((head_right ? 1.0 : 0.0) - state->head_rate);
        }
        if (config_.trace && stats_.observed % 256 == 0) {
            print("running");
        }
    }

    void print(const char* when) const {
        std::fprintf(stderr,
                     "lookup draft (ledger T78) %s: rounds %llu, head only %llu, lookup only %llu, "
                     "agree %llu, diverged %llu (lookup chosen %llu; at the difference lookup right "
                     "%llu, head right %llu of %llu), drafts accepted %llu of %llu, in lookup rounds "
                     "%llu of %llu, positions indexed %llu, index builds %llu, no slot %llu\n",
                     when,
                     ull(stats_.rounds),
                     ull(stats_.head_only),
                     ull(stats_.lookup_only),
                     ull(stats_.agree),
                     ull(stats_.diverged),
                     ull(stats_.chose_lookup),
                     ull(stats_.lookup_right),
                     ull(stats_.head_right),
                     ull(stats_.learned),
                     ull(stats_.accepted),
                     ull(stats_.drafted),
                     ull(stats_.lookup_accepted),
                     ull(stats_.lookup_drafted),
                     ull(stats_.ingested),
                     ull(stats_.rebuilds),
                     ull(stats_.no_slot));
    }

    /// Lanes holding an index slot (at most config().lanes).
    [[nodiscard]] std::size_t pooled_lanes() const noexcept {
        return lanes_.size();
    }
    /// The lane's recent rates of being right at the first difference (lookup, head), or {-1, -1}
    /// when the lane holds no slot. For the host tests.
    [[nodiscard]] std::array<double, 2> rates(std::uint32_t lane) const noexcept {
        for (const auto& s : lanes_) {
            if (s.lane == lane) {
                return {s.lookup_rate, s.head_rate};
            }
        }
        return {-1.0, -1.0};
    }

private:
    static constexpr double kRateWeight = 0.125;
    static unsigned long long ull(std::uint64_t v) noexcept {
        return static_cast<unsigned long long>(v);
    }

    struct Pending {
        Source source = Source::None;
        bool lookup_used = false;  // the verify carries lookup tokens past the head's
        std::uint32_t count = 0;
        std::int32_t diverge_at = -1;
        Token lookup_token{};
        Token head_token{};
    };
    struct LaneState {
        std::uint32_t lane = 0;
        std::uint64_t last_use = 0;    // choose() call count at the lane's last round
        std::uint64_t last_round = 0;  // round_ at the lane's last round
        Index<Token> index;
        Pending pending;
        double lookup_rate = 0.5;
        double head_rate = 0.5;
    };

    LaneState* find_lane(std::uint32_t lane) noexcept {
        for (auto& s : lanes_) {
            if (s.lane == lane) {
                return &s;
            }
        }
        return nullptr;
    }

    /// The lane's slot, or null when every slot belongs to a lane of the previous or the current
    /// round (or a new slot cannot be allocated): the caller then keeps the head's drafts.
    LaneState* lane_state(std::uint32_t lane) {
        clock_ += 1;
        if (LaneState* found = find_lane(lane)) {
            found->last_use = clock_;
            found->last_round = round_;
            return found;
        }
        if (lanes_.size() < config_.lanes) {
            const std::size_t before = lanes_.size();
            try {
                lanes_.emplace_back();
                lanes_.back().index.configure(config_);
            } catch (const std::bad_alloc&) {
                if (lanes_.size() > before) {
                    lanes_.pop_back();
                }
                return nullptr;
            }
            LaneState& fresh = lanes_.back();
            fresh.lane = lane;
            fresh.last_use = clock_;
            fresh.last_round = round_;
            stats_.rebuilds += 1;
            return &fresh;
        }
        auto victim = std::min_element(lanes_.begin(), lanes_.end(), [](const LaneState& a, const LaneState& b) {
            return a.last_use < b.last_use;
        });
        if (victim->last_round + 1 >= round_) {
            return nullptr;  // the least recently used lane ran in the previous or this round
        }
        victim->index.reset();
        stats_.rebuilds += 1;
        victim->pending = Pending{};
        victim->lookup_rate = 0.5;
        victim->head_rate = 0.5;
        victim->lane = lane;
        victim->last_use = clock_;
        victim->last_round = round_;
        return &*victim;
    }

    Config config_;
    std::vector<LaneState> lanes_;
    std::uint64_t clock_ = 0;
    std::uint64_t round_ = 0;
    Stats stats_;
};

}  // namespace surogate_fork::lookup_draft
