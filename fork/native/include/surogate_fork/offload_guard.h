// Fork-owned (ledger T153). --offload-embeddings on an artifact whose output head is its token embedding.
//
// A converter that notices tie_word_embeddings stores the vocabulary table once, as text/token_embedding, and writes
// no text/output_head object; the qwen3_5, gemma3, gemma4, gemma4_e and gemma4_moe targets then bind the output head
// to that same object (`binder.has("text/output_head") ? ... : out.token_embedding`). Upstream's Binder::offloads banks
// text/token_embedding in mapped host memory whenever --offload-embeddings is given, so on such an artifact the head
// is offloaded too, without being asked for: every decode round reads the whole V x H table over PCIe (the embedding
// alone would read one row a token). The upstream CLI text says so ("When a model shares its embeddings and output
// head, offloading either one moves their shared weights to RAM"), but nothing tells the operator at startup, and a
// memory arm that adds --offload-embeddings to such a model measures a slow head instead of the saved embedding.
//
// The guard (one call, Binder::set_offload in csrc/src/serve/artifact/binder.cpp, before any object is bound) refuses
// exactly that combination with std::invalid_argument: --offload-embeddings given, --offload-output-head not given,
// the artifact holds text/token_embedding and no text/output_head. Passing --offload-output-head as well states that
// the head belongs in host memory, and upstream's placement is kept (the shared table is banked, as before). Off
// unless --offload-embeddings is used: without it, or on an artifact with its own text/output_head (every qwen3
// artifact: that converter always writes the head; every untied checkpoint), nothing changes. The message starts with
// "[fork T153]" so a log reader finds it. No GPU work is involved; host test fork/patches/tests/native/test_offload_guard.py.

#pragma once

#include <stdexcept>

namespace surogate_fork::offload_guard {

inline constexpr const char* kTiedHeadMessage =
    "[fork T153] --offload-embeddings refused: this artifact has no text/output_head, so its output head is "
    "text/token_embedding (a tied head) and offloading the embedding would put the head in host memory too, read "
    "in full over PCIe every decode round; add --offload-output-head to place the shared table in host memory "
    "anyway, or drop --offload-embeddings";

/// Whether the requested placement would offload a tied output head that was not asked for.
constexpr bool refuses(bool offload_embeddings, bool offload_output_head, bool has_token_embedding,
                       bool has_output_head) noexcept {
    return offload_embeddings && !offload_output_head && has_token_embedding && !has_output_head;
}

/// Throws std::invalid_argument(kTiedHeadMessage) when refuses(...) holds; otherwise does nothing.
inline void check_tied_head(bool offload_embeddings, bool offload_output_head, bool has_token_embedding,
                            bool has_output_head) {
    if (refuses(offload_embeddings, offload_output_head, has_token_embedding, has_output_head)) {
        throw std::invalid_argument(kTiedHeadMessage);
    }
}

} // namespace surogate_fork::offload_guard
