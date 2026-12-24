// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Resident quantized frozen base (fork ledger T113, T114; roadmap train-native item 16): the decisions, without CUDA,
// so fork/native/tests/host/frozen_base_check.cpp (run by fork/patches/tests/native/test_frozen_base_storage.py) tests
// the code production runs.
//
// SUROGATE_FORK_FROZEN_BASE_STORAGE (read once per process):
//   bf16 or unset              upstream: every frozen block weight keeps its BF16 copy beside the FP8/FP4 images.
//   quantized_resident         (T113) LoRA on fp8-hybrid or the CUTLASS nvfp4 recipe: every eligible frozen block
//                              weight keeps only the images its GEMMs read (FP8: forward (N,K) and W^T (K,N); NVFP4:
//                              forward and W^T blobs), built by the executor's own cache code. The GEMMs then read the
//                              same images as with upstream's caches, so results are those of upstream with both
//                              caches primed.
//   quantized_resident_lean    (T114) fp8-hybrid only: as above, but the W^T image is built only for square
//                              weights; the dgrad of a non-square weight reads the forward image, which the recipe
//                              transposes per call (the path of T35's tiered cache). 1 B/param resident instead of 2.
//
// The trainer's order of calls (py_train.cpp main_loop: the model and its parameter store, then allocate_run_state,
// which compiles both graphs and allocates the phase arenas; Python calls import_weights or init_weights only after
// the constructor) decides where the BF16 storage goes:
//   construction     the store leaves every candidate (deferred_at_construction: frozen rank-2 BF16 block matmul
//                    weight) without storage;
//   first compile    after both graphs are compiled and before the arenas (convert_point ReleaseBeforeFill): the
//                    candidates that turn out ineligible get their storage, the eligible ones stay released
//                    (compile_action), so the arenas are allocated into memory the BF16 base never took;
//   import / init    each released weight is written into one transient BF16 buffer, its images are built from it,
//                    and the buffer is freed (fill_target); the device holds at most the converted state plus one
//                    weight's buffer and images (transient_fill_totals).
// When the weights are already written at the first compile (another order), the images are built from the BF16
// storage there and it is freed before the arenas (AtCompile); at the first forward only when the compile hook did
// not run (AtFirstForward, BF16 base and arenas at once).
//
// Every reader of a released weight's BF16 bytes fails loudly: the matmul call sites check that an image serves the
// call (served()), the BF16 GEMMs and the priming loops check released(), export reloads the weight from the file
// it was imported from, and GRPO's shared base refuses. The complete reader list is in fork/docs/performance.md
// ("常驻的量化冻结 base").

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace surogate_fork::frozen_base {

enum class Mode : std::uint8_t {
    Bf16,
    QuantizedResident,
    QuantizedResidentLean
};

inline const char* mode_name(Mode m) {
    switch (m) {
        case Mode::Bf16: return "bf16";
        case Mode::QuantizedResident: return "quantized_resident";
        case Mode::QuantizedResidentLean: return "quantized_resident_lean";
    }
    return "bf16";
}

/// The value of SUROGATE_FORK_FROZEN_BASE_STORAGE. Unset or empty is bf16; any other value throws.
inline Mode parse_mode(const char* raw) {
    if (raw == nullptr || raw[0] == '\0') return Mode::Bf16;
    const std::string v(raw);
    if (v == "bf16") return Mode::Bf16;
    if (v == "quantized_resident") return Mode::QuantizedResident;
    if (v == "quantized_resident_lean") return Mode::QuantizedResidentLean;
    throw std::invalid_argument("SUROGATE_FORK_FROZEN_BASE_STORAGE='" + v +
                                "': expected bf16, quantized_resident or quantized_resident_lean");
}

/// Which quantized path the run's recipe gives frozen weights.
enum class Recipe : std::uint8_t {
    Other,         ///< BF16, FP8 without the hybrid backward, the cuDNN nvfp4 backend, ...
    Fp8Hybrid,     ///< fp8-hybrid: E4M3 forward and dgrad (FP8HybridRecipe)
    Nvfp4Cutlass,  ///< nvfp4 on the CUTLASS backend: consumes ctx.cached_fp4_* (NVFP4Recipe::*_cutlass)
};

// ---- the run ------------------------------------------------------------------------------------------------

struct RunFacts {
    bool lora = false;            ///< LoRA enabled: the base is frozen
    bool qlora = false;           ///< a QLoRA provider holds the base (external parameters): not BF16
    bool weight_manager = false;  ///< DslWeightManager present (offload_master, cpu_training, ZeRO-3, master dtype)
    Recipe recipe = Recipe::Other;
    bool fp8_cache_off = false;       ///< fp8_weight_cache: off (and SUROGATE_ENABLE_FP8_WEIGHT_CACHE unset)
    bool fp4_transposed_off = false;  ///< SUROGATE_DISABLE_FP4_WEIGHT_CACHE_T set
    bool tiled_mlp = false;           ///< the compiled graphs run MLP projections on row tiles
    bool capturing = false;           ///< the conversion would run inside a stream capture (no allocation, no free)
};

/// Why the policy cannot run, or an empty string. The executor throws std::invalid_argument with this text.
inline std::string run_refusal(const RunFacts& r, Mode m) {
    if (m == Mode::Bf16) return {};
    if (!r.lora) return "it applies to LoRA (a frozen base); this run trains the base";
    if (r.qlora) return "the QLoRA base is held by its quantized provider, there is no BF16 copy to release";
    if (r.weight_manager) {
        return "the weight manager holds the masters (offload_master, cpu_training, sharded weights or a master "
               "dtype other than the model dtype); those paths stream or convert the masters themselves";
    }
    if (r.recipe == Recipe::Other) {
        return "it needs the fp8-hybrid recipe or the nvfp4 recipe on the CUTLASS backend (fp4_backend: cutlass)";
    }
    if (m == Mode::QuantizedResidentLean && r.recipe != Recipe::Fp8Hybrid) {
        return "quantized_resident_lean applies to fp8-hybrid only (an NVFP4 W^T rebuilt from the forward blob is "
               "not the W^T the BF16 weight gives); use quantized_resident";
    }
    if (r.recipe == Recipe::Fp8Hybrid && r.fp8_cache_off) {
        return "fp8_weight_cache: off asks for no FP8 weight images, and the released weights have no other source";
    }
    if (r.recipe == Recipe::Nvfp4Cutlass && r.fp4_transposed_off) {
        return "SUROGATE_DISABLE_FP4_WEIGHT_CACHE_T turns the W^T images off, and the dgrad would read the BF16 weight";
    }
    if (r.tiled_mlp) return "tiled MLP runs the projections on row tiles, which take the BF16 GEMM";
    if (r.capturing) {
        return "the conversion would run inside a stream capture (the first compile did not convert and the first "
               "forward is captured, SUROGATE_DSL_GRAPH_SKIP_WARMUP?), and it allocates and frees; run the first "
               "step eagerly";
    }
    return {};
}

// ---- when the conversion runs --------------------------------------------------------------------------------

/// Where GraphExecutor converts. At the first compile, between the graph compile and the allocation of the phase
/// arenas: when the parameters already hold their contents (import_weights or init_weights ran first), the images
/// are built from the BF16 storage and it is freed (AtCompile); when they do not (the trainer's order: the
/// constructor compiles, Python imports afterwards), the eligible weights stay without storage and get their images
/// when they are written (ReleaseBeforeFill). Either way the arenas are allocated into memory the BF16 copies do not
/// hold. At the first forward (AtFirstForward) only when the compile hook did not run; the arenas then sit beside
/// the BF16 base.
enum class ConvertPoint : std::uint8_t {
    NotYet,             ///< compile time, but the graphs are missing or the arenas exist: leave it to the forward
    AtCompile,          ///< compile time, before the arenas, contents written: build the images, free the BF16
    ReleaseBeforeFill,  ///< compile time, before the arenas, nothing written yet: release, images at the fill
    AtFirstForward      ///< the first forward, the arenas already allocated
};

inline ConvertPoint convert_point(bool at_compile, bool graphs_compiled, bool arenas_allocated, bool contents_valid) {
    if (!at_compile) return ConvertPoint::AtFirstForward;
    if (!graphs_compiled || arenas_allocated) return ConvertPoint::NotYet;
    return contents_valid ? ConvertPoint::AtCompile : ConvertPoint::ReleaseBeforeFill;
}

/// DslParamStore's constructor, under any mode but bf16: whether a parameter is created without storage. A
/// superset of the eligible weights (ineligible_reason needs the compiled graphs and the recipe): a frozen local
/// rank-2 BF16 block matmul weight that is not a router gate or a shared expert. Nothing reads or writes a
/// parameter before the first compile in the trainer's order; that compile gives storage to the ones that turn out
/// ineligible (compile_action Allocate), before the arenas.
inline bool deferred_at_construction(Mode m,
                                     bool frozen_base,
                                     bool local,
                                     bool bf16,
                                     int rank,
                                     bool block_matmul,
                                     bool router_gate,
                                     bool shared_expert) {
    return m != Mode::Bf16 && frozen_base && local && bf16 && rank == 2 && block_matmul && !router_gate &&
           !shared_expert;
}

/// What the conversion does with one frozen local parameter.
enum class CompileAction : std::uint8_t {
    Keep,          ///< ineligible, has storage: as upstream
    Allocate,      ///< ineligible (or written without storage), deferred at construction: storage now
    BuildAndFree,  ///< eligible, contents written: images from the BF16 storage, then free it
    Free,          ///< eligible, nothing written, storage present: free it, images at the fill
    StayReleased   ///< eligible, nothing written, no storage (deferred): images at the fill
};

inline CompileAction compile_action(bool eligible, bool has_storage, bool contents_written) {
    if (!eligible || (contents_written && !has_storage)) return has_storage ? CompileAction::Keep : CompileAction::Allocate;
    if (contents_written) return CompileAction::BuildAndFree;
    return has_storage ? CompileAction::Free : CompileAction::StayReleased;
}

/// import_weights / init_weights, per parameter: where the values go.
enum class FillTarget : std::uint8_t {
    Param,      ///< the parameter's storage (not released): as upstream
    Transient,  ///< released and the executor has converted: a transient buffer, images built from it, freed
    Allocate    ///< released but no compiled executor (another order): the parameter gets its storage back
};

inline FillTarget fill_target(bool released, bool executor_converted) {
    if (!released) return FillTarget::Param;
    return executor_converted ? FillTarget::Transient : FillTarget::Allocate;
}

// ---- one weight -----------------------------------------------------------------------------------------------

/// One compiled op that names the weight among its inputs or outputs.
struct ConsumerFacts {
    enum class Kind : std::uint8_t {
        MatmulForward,   ///< CompiledOpType::Matmul or MatmulBias (dispatch_matmul)
        MatmulBackward,  ///< CompiledOpType::MatmulBackward (dispatch_matmul_backward)
        Other
    };
    Kind kind = Kind::Other;
    bool weight_input = false;   ///< the weight is the op's weight operand (input 1 forward, input 2 backward)
    bool output = false;         ///< the weight is among the op's outputs
    bool nt = false;             ///< op.attrs.transpose == NT
    bool allow_quant = false;    ///< op.attrs.allow_quant
    bool matmul_op = false;      ///< op.attrs.matmul_op has a value
    bool in_tile_group = false;  ///< inside a tiled-MLP op range
};

/// A consumer the images can serve: a quantized NT matmul (forward or dgrad) that reads the weight as its weight
/// operand. Anything else (views, other ops, other operand slots, tiled MLP) reads the BF16 bytes.
inline bool consumer_ok(const ConsumerFacts& c) {
    if (c.output || c.in_tile_group || !c.weight_input) return false;
    if (c.kind == ConsumerFacts::Kind::Other) return false;
    return c.nt && c.allow_quant && c.matmul_op;
}

/// The compiled op as the consumer scan sees it (GraphExecutor::fork_frozen_base_convert fills it from CompiledOp).
struct OpFacts {
    enum class Type : std::uint8_t {
        Matmul,          ///< CompiledOpType::Matmul
        MatmulBias,      ///< CompiledOpType::MatmulBias
        MatmulBackward,  ///< CompiledOpType::MatmulBackward
        Other
    };
    Type type = Type::Other;
    bool backward_graph = false;  ///< the op is in the compiled backward graph
    bool nt = false;              ///< op.attrs.transpose == EMMTranspose::NT
    bool allow_quant = false;     ///< op.attrs.allow_quant
    bool matmul_op = false;       ///< op.attrs.matmul_op has a value
    bool in_tile_group = false;   ///< tile_mask() marks the op
};

/// The weight operand's input slot: dispatch_matmul reads op.inputs[1], dispatch_matmul_backward op.inputs[2].
inline std::size_t weight_operand_slot(bool backward_graph) {
    return backward_graph ? 2 : 1;
}

/// Input `slot` of `op` names the parameter.
inline ConsumerFacts consumer_of_input(const OpFacts& op, std::size_t slot) {
    ConsumerFacts c;
    if (!op.backward_graph && (op.type == OpFacts::Type::Matmul || op.type == OpFacts::Type::MatmulBias)) {
        c.kind = ConsumerFacts::Kind::MatmulForward;
    } else if (op.backward_graph && op.type == OpFacts::Type::MatmulBackward) {
        c.kind = ConsumerFacts::Kind::MatmulBackward;
    }
    c.weight_input = slot == weight_operand_slot(op.backward_graph);
    c.nt = op.nt;
    c.allow_quant = op.allow_quant;
    c.matmul_op = op.matmul_op;
    c.in_tile_group = op.in_tile_group;
    return c;
}

/// An output of `op` names the parameter (an op writes it: never served by an image).
inline ConsumerFacts consumer_of_output(const OpFacts& op) {
    ConsumerFacts c = consumer_of_input(op, weight_operand_slot(op.backward_graph));
    c.output = true;
    return c;
}

/// The ops inside the tiled-MLP ranges [start, end] (inclusive, clipped to the graph).
inline std::vector<char> tile_mask(std::size_t n_ops, const std::vector<std::pair<std::size_t, std::size_t>>& ranges) {
    std::vector<char> in_tile(n_ops, 0);
    for (const auto& [lo, hi] : ranges) {
        for (std::size_t i = lo; i <= hi && i < n_ops; ++i)
            in_tile[i] = 1;
    }
    return in_tile;
}

/// Every consumer of one parameter, over both graphs.
struct ConsumerTally {
    int count = 0;
    bool ok = true;
};

inline void tally(ConsumerTally& t, const ConsumerFacts& c) {
    ++t.count;
    t.ok = t.ok && consumer_ok(c);
}

struct WeightFacts {
    bool trainable = false;
    bool external = false;       ///< QLoRA provider parameter
    bool storage_alias = false;  ///< tied lm_head (the embedding's storage)
    bool bf16 = false;
    int rank = 0;
    long rows = 0;               ///< N (output features)
    long cols = 0;               ///< K (input features)
    bool block_matmul = false;   ///< matmul_op_from_weight has a value with a layer index >= 0
    bool quant_layer = false;    ///< allow_quant_layer (skip_quant_first/last_layers)
    bool router_gate = false;    ///< is_mlp_gate_weight
    bool shared_expert = false;  ///< tensor_role_is_shared_expert_name (forced onto the BF16 GEMM)
    bool moe_qkv = false;        ///< QKV of a model with experts: disable_frozen_moe_qkv_recipe sends its dgrad to BF16
    int consumers = 0;
    bool consumers_ok = false;    ///< every consumer passes consumer_ok
    bool own_allocation = false;  ///< its storage is its own allocator allocation (not inside an arena slab)
};

/// nullptr when the weight's BF16 copy may be released, else why not.
inline const char* ineligible_reason(const WeightFacts& w, Recipe recipe) {
    if (w.trainable) return "trainable";
    if (w.external) return "held by the QLoRA provider";
    if (w.storage_alias) return "tied to the embedding";
    if (!w.bf16 || w.rank != 2 || w.rows <= 0 || w.cols <= 0) return "not a rank-2 BF16 tensor";
    if (!w.block_matmul) return "not a block matmul weight";
    if (w.router_gate) return "router gate";
    if (w.shared_expert) return "shared expert (BF16 GEMM)";
    if (w.moe_qkv) return "QKV of an MoE model (its frozen dgrad takes the BF16 GEMM)";
    if (!w.quant_layer) return "skip_quant layer (BF16 GEMM)";
    if (w.consumers == 0) return "no compiled op reads it";
    if (!w.consumers_ok) return "an op other than a quantized NT matmul reads it";
    if (recipe == Recipe::Nvfp4Cutlass && (w.rows % 2 != 0 || w.cols % 2 != 0)) return "odd dimension (NVFP4 packing)";
    if (!w.own_allocation) return "its storage is inside an arena slab";
    return nullptr;
}

/// The images a released weight needs, all built before its BF16 storage is freed.
struct Images {
    bool fp8_forward = false;     ///< mFP8WeightCache (N,K)
    bool fp8_transposed = false;  ///< mFP8WeightCacheT (K,N)
    bool fp4_forward = false;     ///< mFP4WeightCache
    bool fp4_transposed = false;  ///< mFP4WeightCacheT
};

inline Images images_for(Mode m, Recipe recipe, long rows, long cols) {
    Images im;
    if (m == Mode::Bf16) return im;
    if (recipe == Recipe::Fp8Hybrid) {
        im.fp8_forward = true;
        // Lean: the recipe tells an (N,K) image from W^T by shape only, so a square weight's forward image would be
        // read as W^T untransposed (fp8_frozen_policy.h, forward_image_serves_dgrad); square weights keep W^T.
        im.fp8_transposed = m == Mode::QuantizedResident || rows == cols;
    } else if (recipe == Recipe::Nvfp4Cutlass) {
        im.fp4_forward = true;
        im.fp4_transposed = true;
    }
    return im;
}

// ---- whether an image serves a matmul call --------------------------------------------------------------------

/// What a matmul call site knows right before it calls the recipe. The FP8 half restates FP8HybridRecipe's entry
/// (forward_matmul / backward_matmul: allow_fp8 and both descriptor predicates, else the BF16 GEMM on ctx.weight;
/// the E4M3 input or E5M2 gradient buffer, else a throw) and its image use (a cached E4M3 image is read instead of
/// quantizing ctx.weight); the FP4 half restates NVFP4Recipe's (allow_fp4 and both descriptor predicates, else the
/// BF16 GEMM; the CUTLASS backend, else the cuDNN path that quantizes ctx.weight; cached data, scales and amax, else
/// quantize ctx.weight). The test pins those upstream lines.
struct ServeFacts {
    bool allow_fp8 = false;
    bool fp8_caps = false;         ///< op_caps has OpCapabilityFp8Eligible
    bool fp8_matmul_caps = false;  ///< matmul_caps has the forward (or backward) FP8 eligibility
    bool fp8_buffer = false;       ///< forward: inp_quant with data; dgrad: dout_quant with data
    bool fp8_image = false;        ///< cached E4M3 image with data, in a layout the recipe reads correctly
    bool allow_fp4 = false;
    bool fp4_caps = false;         ///< op_caps has OpCapabilityFp4Eligible
    bool fp4_matmul_caps = false;  ///< matmul_caps has the forward (or backward) FP4 eligibility
    bool fp4_cutlass = false;      ///< recipe->is_nvfp4_cutlass()
    bool fp4_image = false;        ///< cached_fp4_data, cached_fp4_scales and cached_fp4_amax all set
};

/// What the call site's MatmulContext holds, as plain values (frozen_base_storage.cpp call_facts reads them).
struct CallFacts {
    bool backward = false;  ///< dgrad call (backward_matmul) rather than forward_matmul
    bool allow_fp8 = false;
    bool fp8_op_cap = false;      ///< op_caps has OpCapabilityFp8Eligible
    bool fp8_matmul_cap = false;  ///< matmul_caps has the FP8 eligibility of this direction
    bool fp8_buffer = false;      ///< forward: inp_quant with data; dgrad: dout_quant with data
    bool cached_fp8 = false;      ///< ctx.cached_weight with data
    bool cached_e4m3 = false;     ///< its dtype is FP8_E4M3
    int cached_rank = 0;
    long cached_rows = 0, cached_cols = 0;  ///< its Sizes[0], Sizes[1]
    long c_out = 0, c_in = 0;               ///< ctx.C_out (N), ctx.C_in (K)
    bool allow_fp4 = false;
    bool fp4_op_cap = false;      ///< op_caps has OpCapabilityFp4Eligible
    bool fp4_matmul_cap = false;  ///< matmul_caps has the FP4 eligibility of this direction
    bool fp4_cutlass = false;     ///< recipe->is_nvfp4_cutlass()
    bool fp4_data = false, fp4_scales = false, fp4_amax = false;  ///< ctx.cached_fp4_data / _scales / _amax set
};

/// The dgrad's FP8 image layout: W^T (K,N) is read as is; a forward (N,K) image is transposed per call, which is
/// right only for a non-square weight (for a square one the (K,N) test matches first).
inline bool fp8_dgrad_image_ok(bool e4m3, long img_rows, long img_cols, long n, long k) {
    if (!e4m3) return false;
    if (img_rows == k && img_cols == n) return true;
    return img_rows == n && img_cols == k && n != k;
}

inline ServeFacts serve_facts(const CallFacts& c) {
    ServeFacts f;
    f.allow_fp8 = c.allow_fp8;
    f.fp8_caps = c.fp8_op_cap;
    f.fp8_matmul_caps = c.fp8_matmul_cap;
    f.fp8_buffer = c.fp8_buffer;
    const bool e4m3 = c.cached_fp8 && c.cached_e4m3 && c.cached_rank == 2;
    f.fp8_image = c.backward ? fp8_dgrad_image_ok(e4m3, c.cached_rows, c.cached_cols, c.c_out, c.c_in) : e4m3;
    f.allow_fp4 = c.allow_fp4;
    f.fp4_caps = c.fp4_op_cap;
    f.fp4_matmul_caps = c.fp4_matmul_cap;
    f.fp4_cutlass = c.fp4_cutlass;
    f.fp4_image = c.fp4_data && c.fp4_scales && c.fp4_amax;
    return f;
}

inline bool served(const ServeFacts& f) {
    const bool fp8 = f.allow_fp8 && f.fp8_caps && f.fp8_matmul_caps && f.fp8_buffer && f.fp8_image;
    const bool fp4 = f.allow_fp4 && f.fp4_caps && f.fp4_matmul_caps && f.fp4_cutlass && f.fp4_image;
    return fp8 || fp4;
}

// ---- bytes ----------------------------------------------------------------------------------------------------

inline std::size_t bf16_bytes(long rows, long cols) {
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * 2;
}

/// One FP8 image: E4M3 data plus its Tensor::STATS_FLOATS stats floats (a separate allocation upstream).
inline std::size_t fp8_image_bytes(long rows, long cols, long stats_floats = 8) {
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) +
           static_cast<std::size_t>(stats_floats) * sizeof(float);
}

/// compute_nvfp4_cutlass_scale_size (quant_nvfp4_cutlass.cu): rows padded to 128, one byte per 16 columns padded
/// to a multiple of 4.
inline std::size_t nvfp4_scale_bytes(long rows, long cols) {
    const long scale_cols = (cols + 15) / 16;
    const long aligned_rows = (rows + 127) / 128 * 128;
    const long aligned_cols = (scale_cols + 3) / 4 * 4;
    return static_cast<std::size_t>(aligned_rows) * static_cast<std::size_t>(aligned_cols);
}

/// One NVFP4 image: packed data (rows x cols/2), CUTLASS scales and the FP32 amax.
inline std::size_t fp4_image_bytes(long rows, long cols) {
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 2) + nvfp4_scale_bytes(rows, cols) +
           sizeof(float);
}

inline std::size_t image_bytes(const Images& im, long rows, long cols) {
    std::size_t b = 0;
    if (im.fp8_forward) b += fp8_image_bytes(rows, cols);
    if (im.fp8_transposed) b += fp8_image_bytes(cols, rows);
    if (im.fp4_forward) b += fp4_image_bytes(rows, cols);
    if (im.fp4_transposed) b += fp4_image_bytes(cols, rows);
    return b;
}

/// The conversion, weight by weight: allocate (or find) the weight's images, then free its BF16 storage. The
/// device holds at most `start + peak_extra`; afterwards `start + net` (negative: memory returned).
struct ConversionStep {
    std::size_t bf16 = 0;    ///< bytes freed after the images exist
    std::size_t images = 0;  ///< bytes the images allocate (0 for images upstream had primed already)
};

struct ConversionTotals {
    std::size_t peak_extra = 0;
    long long net = 0;
    std::size_t freed = 0;
    std::size_t allocated = 0;
};

inline ConversionTotals conversion_totals(const std::vector<ConversionStep>& steps) {
    ConversionTotals t;
    long long level = 0;
    long long peak = 0;
    for (const auto& s : steps) {
        level += static_cast<long long>(s.images);
        peak = std::max(peak, level);
        level -= static_cast<long long>(s.bf16);
        t.freed += s.bf16;
        t.allocated += s.images;
    }
    t.peak_extra = static_cast<std::size_t>(peak);
    t.net = level;
    return t;
}

/// The fill through a transient buffer, weight by weight: allocate the BF16 buffer, write it, allocate (or find)
/// the images, build them, free the buffer. The device holds at most `start + peak_extra` (the images built so far
/// plus one weight's buffer and images); afterwards `start + net`, net = the images (nothing resident is freed).
inline ConversionTotals transient_fill_totals(const std::vector<ConversionStep>& steps) {
    ConversionTotals t;
    long long level = 0;
    long long peak = 0;
    for (const auto& s : steps) {
        level += static_cast<long long>(s.bf16) + static_cast<long long>(s.images);
        peak = std::max(peak, level);
        level -= static_cast<long long>(s.bf16);
        t.allocated += s.images;
    }
    t.peak_extra = static_cast<std::size_t>(peak);
    t.net = level;
    return t;
}

/// The highest device level over the first compile and the first forward, relative to the level before the
/// conversion: the conversion's own transient (conv.peak_extra above its start) and the phase arenas (`arenas`
/// bytes), allocated after the conversion (convert_point AtCompile) or before it (AtFirstForward). With the
/// conversion first the peak is the converted state plus the arenas (net is negative: the freed bytes hold the
/// arenas); with the arenas first it is the BF16 base plus the arenas plus the transient.
inline long long first_step_peak(const ConversionTotals& conv, std::size_t arenas, bool convert_before_arenas) {
    const long long a = static_cast<long long>(arenas);
    const long long during = static_cast<long long>(conv.peak_extra);
    if (convert_before_arenas) return std::max(during, conv.net + a);
    return a + std::max(during, 0LL);
}

}  // namespace surogate_fork::frozen_base
