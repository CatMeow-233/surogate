// Host-side state of the fused decode norm (ledger T63), with no CUDA dependency: the window that
// arms one norm and scopes its planes, the per-thread binding the consumers look the planes up in,
// and the kernel choice the fused norm makes for a row width. ggml_decode_fusion.h includes this;
// the host check (fork/native/tests/host/ggml_decode_fusion_check.cpp) compiles it on its own,
// with its own definitions of norm_q8_enabled() and thread_binding().

#pragma once

#include <cstddef>
#include <cstdint>

struct __half2; // cuda_fp16.h declares it the same way

namespace surogate_fork::ggml_decode_fusion {

/// SUROGATE_FORK_GGML_NORM_Q8=1, read once per process (ggml_decode_fusion.cu).
[[nodiscard]] bool norm_q8_enabled() noexcept;

/// Most token columns the fused norm serves (the decode and verify widths).
inline constexpr std::int32_t kNormQ8MaxTokens = 8;

/// Bytes of the planes for `tokens` columns of width d (q8_1_bytes: tokens x d/32 blocks of 36 bytes, 32 int8
/// codes and one half2).
constexpr std::size_t norm_q8_planes_bytes(std::int32_t d, std::int32_t tokens) {
    return d > 0 && tokens > 0 ? static_cast<std::size_t>(tokens) * static_cast<std::size_t>(d / 32) * 36U : 0U;
}

/// What the shared planes buffer is grown to when a norm of width d at `tokens` columns finds it short outside
/// a capture: the planes of kNormQ8MaxTokens columns (or of `tokens`, if more). The buffer cannot grow under a
/// capture, and the load-time warm-up runs its eager rounds at 1 lane and at the batch limit (past
/// kNormQ8MaxTokens, never fused), so sized by the 1-lane round alone it would decline the wider decode graphs
/// of a model with d > 7281 (8 columns are 9 x d bytes, above the 64 KiB rounding), silently.
constexpr std::size_t norm_q8_planes_reserve(std::int32_t d, std::int32_t tokens) {
    return norm_q8_planes_bytes(d, tokens > kNormQ8MaxTokens ? tokens : kNormQ8MaxTokens);
}

/// The planes of `x` [k, tokens] that the open window's norm wrote. `scratch` and `bytes` are
/// the whole buffer in linear_prequantized_launch's layout; `codes` and `ds` point into it.
struct BoundPlanes {
    std::int8_t* codes = nullptr;
    __half2* ds        = nullptr;
    void* scratch      = nullptr;
    std::size_t bytes  = 0;
};

/// One thread's window state: armed (the next fused norm may run), then bound (its planes are
/// readable for its output), then cleared when the window closes.
class NormQ8Binding {
public:
    void arm() noexcept {
        *this  = NormQ8Binding{};
        armed_ = true;
    }
    void clear() noexcept { *this = NormQ8Binding{}; }
    /// True once per arm(): the norm that takes it is the one the window armed.
    [[nodiscard]] bool take_arm() noexcept {
        const bool armed = armed_;
        armed_           = false;
        return armed;
    }
    void bind(const void* x, std::int32_t k, std::int32_t tokens,
              const BoundPlanes& planes) noexcept {
        bound_  = true;
        x_      = x;
        k_      = k;
        tokens_ = tokens;
        planes_ = planes;
    }
    [[nodiscard]] const BoundPlanes* find(const void* x, std::int32_t k,
                                          std::int32_t tokens) const noexcept {
        if (!bound_ || x == nullptr || x != x_ || k != k_ || tokens != tokens_) { return nullptr; }
        return &planes_;
    }

private:
    bool armed_          = false;
    bool bound_          = false;
    const void* x_       = nullptr;
    std::int32_t k_      = 0;
    std::int32_t tokens_ = 0;
    BoundPlanes planes_;
};

/// The calling thread's binding (one per thread, ggml_decode_fusion.cu).
[[nodiscard]] NormQ8Binding& thread_binding() noexcept;

/// Arms the next rmsnorm_q8 on this thread, for the block whose input projection follows. The
/// planes it writes are readable through bound_planes until close() or the destructor. Inert when
/// the switch is off or `decode` is false.
class NormQ8Window {
public:
    explicit NormQ8Window(bool decode) noexcept : open_(decode && norm_q8_enabled()) {
        if (open_) { thread_binding().arm(); }
    }
    ~NormQ8Window() { close(); }
    NormQ8Window(const NormQ8Window&)            = delete;
    NormQ8Window& operator=(const NormQ8Window&) = delete;
    void close() noexcept {
        if (open_) {
            thread_binding().clear();
            open_ = false;
        }
    }

private:
    bool open_ = false;
};

/// The planes of `x` [k, tokens] that the open window's norm wrote, or nullptr.
[[nodiscard]] inline const BoundPlanes* bound_planes(const void* x, std::int32_t k,
                                                     std::int32_t tokens) noexcept {
    return thread_binding().find(x, k, tokens);
}

// ------------------------------------------------------------------ the fused norm's kernel choice

/// launch_rmsnorm's block choice for the CTA kernel (rmsnorm_cta_block in
/// csrc/src/serve/ops/launcher/rmsnorm.cu, where it is file-local), copied and pinned by
/// fork/patches/tests/native/test_ggml_decode_fusion.py.
constexpr int rmsnorm_cta_block(std::int32_t d) {
    if (d >= 512 && d <= 3072 && d % 512 == 0) { return 256; }
    if (d > 3072 && d <= 8192 && d % 1024 == 0) { return 512; }
    if (d % 64 == 0 && d <= 8192) { return d <= 1536 ? 128 : (d <= 3072 ? 256 : 512); }
    return 0;
}

/// launch_rmsnorm's register budget for each CTA block size (kRmsCtaMaxPairs there).
constexpr int rms_cta_max_pairs(int block) { return block == 512 ? 8 : 6; }

enum class NormQ8Kernel { None, D2048, Cta };

struct NormQ8Route {
    NormQ8Kernel kernel = NormQ8Kernel::None;
    int block           = 0;
};

/// The kernel the fused norm runs for a BF16 row of width d at `tokens` columns: the one
/// launch_rmsnorm picks for an aligned Plain/Offset row where that is the CTA or the d2048 kernel,
/// None elsewhere (d128 and warp kernels up to 256, the generic kernel, more than
/// kNormQ8MaxTokens columns, or d not a whole number of q8_1 groups).
constexpr NormQ8Route norm_q8_route(std::int32_t d, std::int32_t tokens, bool unit_offset) {
    if (d <= 0 || d % 32 != 0 || tokens <= 0 || tokens > kNormQ8MaxTokens) { return {}; }
    if (d == 2048 && !unit_offset) { return {NormQ8Kernel::D2048, 512}; }
    const int block = d <= 256 ? 0 : rmsnorm_cta_block(d);
    if (block == 0) { return {}; }
    return {NormQ8Kernel::Cta, block};
}

} // namespace surogate_fork::ggml_decode_fusion
