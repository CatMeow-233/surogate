// Fork-owned (ledger T66). Which W8 objects the serve engine's derived-plane projection counts.
//
// targets::projected_derived_residency_bytes (csrc/src/serve/targets/registry.cpp) reserves 1.5x the
// bytes of every W8G32_F16S device object before the KV cache is sized, because the FP8/FP4 and
// Marlin residencies derive a second copy of the W8 weights a GEMM adopts. A token embedding is
// read only by the gather (ops::embedding -> embed_gather_w8_launch); no GEMM ever receives it,
// so nothing derives a plane from it, unless the artifact ties its LM head to it. A tied artifact
// stores no `text/output_head` object (the converters resolve `lm_head` to the embedding table and
// the targets bind the head to the embedding's handle), which is the same test Binder::offloads
// uses for the tied case. `mtp/token_embedding` is a logical alias of the text embedding in the
// qwen3_5 converter; it is matched too so an artifact that ever stores it as an object is treated
// like the text table.
//
// SUROGATE_FORK_SERVE_SKIP_EMBED_PROJECTION=1 leaves those objects out of the projection when the
// artifact has its own `text/output_head`; unset or any other value keeps upstream's sum. Read once
// per process. The projection only sizes the KV cache: outputs are bit-identical either way, and
// the switch moves only the KV capacity the engine reports at startup.
#pragma once

#include <cstdlib>
#include <cstring>
#include <string_view>

namespace surogate_fork::serve_derived_projection {

inline bool skip_embedding_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("SUROGATE_FORK_SERVE_SKIP_EMBED_PROJECTION");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

/// A gather-only token embedding: its bytes derive no plane when the head is a separate object.
inline bool is_gathered_embedding(std::string_view name) noexcept {
    return name == "text/token_embedding" || name == "mtp/token_embedding";
}

/// True when the projection leaves the object named `name` out. `skip` is the switch,
/// `has_separate_head` whether the artifact stores a `text/output_head` object.
inline bool excluded(std::string_view name, bool skip, bool has_separate_head) noexcept {
    return skip && has_separate_head && is_gathered_embedding(name);
}

}  // namespace surogate_fork::serve_derived_projection
