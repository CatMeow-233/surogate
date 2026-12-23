// Fork-owned (ledger T116). The max_seqlen that CompiledExecutor's flash_attention dispatch hands the
// varlen kernels (csrc/src/runtime/attention/flash_attention.cpp, forward and backward).
//
// Under a full-step CUDA graph with packed documents (cap-and-pad, graph_executor.cpp set_doc_masking)
// the kernels are captured with num_docs = cap and max_seqlen = B*T, "a single doc spanning all tokens",
// so one graph replays any topology. Documents never cross a row: compute_doc_masking
// (causal_lm_execution_profile.cpp) starts a document at every row start, the per-row list of a
// boundary-free micro-step is {0, T, ..., B*T} (T17), and the slices train_step_graphed stages come from
// the same per-row scan (surogate_fork/doc_mask_staging.h). T therefore bounds every document of every
// replay. FlashAttention-2 sizes its grids from max_seqlen: ceil(max_seqlen / kBlockM) x cap x Hq for the
// forward, dot_do_o and convert_dQ, ceil(max_seqlen / kBlockN) x cap x Hq for the atomic (and T115's)
// backward. With B*T, (B-1)/B of those thread blocks find no rows and return; with T they are not launched.
// Every launched block does what it did before (offsets come from cu_seqlens; seqlen_q only bounds the
// grid and the split path's key-block loop, whose extra iterations returned at once), so the results are
// the same bits. mem_eff already computes min(max_seqlen, T) itself.
//
// SUROGATE_FORK_DOCMASK_ROW_BOUND (read once per process): unset or "1" = the row bound (default), "0" =
// upstream's value. The first bounded launch prints one line ("[fork T116] cap-and-pad flash attention: ...").
// A max_seqlen above T that is not the cap-and-pad placeholder (B*T) would be a document longer than a row,
// which no producer makes; it is passed through unchanged (upstream's behaviour) with one warning, never clamped.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace surogate_fork::docmask_row_bound {

inline bool parse_switch(const char* value) {
    return !(value != nullptr && std::string_view(value) == "0");
}

inline bool enabled() {
    static const bool on = parse_switch(std::getenv("SUROGATE_FORK_DOCMASK_ROW_BOUND"));
    return on;
}

enum class Kind {
    Unchanged,  ///< switch off, dense or chunked call, or max_seqlen <= T already
    RowBound,   ///< the cap-and-pad placeholder B*T, launched as T
    Anomaly,    ///< above T but not B*T: passed through, warned once
};

/// rows_len = T (the executor's row length), total_q = the call's token count (B*T under cap-and-pad).
inline Kind classify(bool on, bool varlen, int max_seqlen, int row_len, int total_q) {
    if (!on || !varlen || row_len <= 0 || max_seqlen <= row_len) return Kind::Unchanged;
    return max_seqlen == total_q ? Kind::RowBound : Kind::Anomaly;
}

inline int launch_max_seqlen(bool on, bool varlen, int max_seqlen, int row_len, int total_q) {
    switch (classify(on, varlen, max_seqlen, row_len, total_q)) {
        case Kind::RowBound: {
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr, "[fork T116] cap-and-pad flash attention: max_seqlen %d (B*T) launched as the row length %d\n",
                             max_seqlen, row_len);
            }
            return row_len;
        }
        case Kind::Anomaly: {
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::fprintf(stderr,
                             "[fork T116] flash_attention: max_seqlen %d exceeds the row length %d but is not the "
                             "cap-and-pad bound %d; launched unchanged\n",
                             max_seqlen, row_len, total_q);
            }
            return max_seqlen;
        }
        default: return max_seqlen;
    }
}

/// The dispatch's call.
inline int launch_max_seqlen(bool varlen, int max_seqlen, int row_len, int total_q) {
    return launch_max_seqlen(enabled(), varlen, max_seqlen, row_len, total_q);
}

}  // namespace surogate_fork::docmask_row_bound
