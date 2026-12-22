// GPU check of ledger T89 (surogate_fork/decode_pdl.h): with SUROGATE_FORK_SERVE_DECODE_PDL=1 the
// GGUF decode chain writes the bytes it writes with the switch off, eagerly and replayed from a
// captured CUDA graph. Built as sinfer_fork_decode_pdl_test by fork/native/cmake/fork_native.cmake
// (serve tests); exit 77 without a GPU.
//
// The chain is two decoder layers through the upstream entry points the hooks sit in:
//   n  = rmsnorm(h)                       ops::rmsnorm (CTA kernel, or d2048 for a plain 2048 row)
//   q  = Wq n, kv = Wkv n                 linear_launch (quantise, then dense_decode at T <= 2 or 3)
//   h += Wo q                             linear_add_launch (dense_decode accumulating into h)
//   n  = rmsnorm(h)
//   s  = swiglu(Wg n, Wu n)               swiglu_decode_launch (the scalar kernel at T = 1)
//   h += Wd s                             linear_add_launch
// with every launch sharing one planes scratch, so a quantise overwrites the planes the previous
// projection read (the write-after-read case), and h is read and written by alternate kernels (the
// read-after-write case two launches apart, which only the transitive wait orders). Widths of 1 to
// 4 columns take the dense twin, 4 and 8 the norm and q8 twins beside the tile kernels.
// A second chain runs the same layers through the call sites T62 and T63 hook, as the family runtime
// runs them: a NormQ8Window around the norm (T63's rmsnorm_q8, else ops::rmsnorm) and the q/kv
// projections (ggml_linear_projections, T62's ranges launch), and one around the norm and
// ggml_swiglu; o and down stay linear_add_launch.
// The switches are read once per process, so the binary runs itself as a child (--emit FILE) for
// four settings of T89 / T62+T63: 0/0, 1/0, 0/1 and 1/1. Each child runs every case of both chains
// eagerly, then captures it (the reset of h from its initial value included), replays the graph 16
// times comparing each replay with the eager bytes, then replays it 16 times back to back and
// compares once; it fails unless every comparison is equal. The parent requires every child's bytes
// to equal the 0/0 child's, and the launch counts: no dependent launch with T89 at 0, every twin
// kind with T89 at 1, T62's and T63's dependent kinds exactly when both T89 and T62+T63 are on,
// and T62's and T63's fused launches exactly when T62+T63 are on.

#include "surogate_fork/decode_pdl.h"
#include "surogate_fork/ggml_decode_fusion.h"

#include "api/ops/linear.h"
#include "api/ops/rmsnorm.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "ops/linear/ggml/ggml_blocks.h"
#include "ops/linear/ggml/ggml_dispatch.h"
#include "ops/linear/ggml/ggml_linear.h"
#include "ops/linear/ggml/ggml_swiglu.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace {

namespace gg     = sinfer::ops::detail::ggml;
namespace pdl    = surogate_fork::decode_pdl;
namespace fusion = surogate_fork::ggml_decode_fusion;
using gg::GgmlType;

constexpr const char* kSwitch      = "SUROGATE_FORK_SERVE_DECODE_PDL";
constexpr const char* kProjections = "SUROGATE_FORK_GGML_FUSED_PROJECTIONS"; // T62
constexpr const char* kNormQ8      = "SUROGATE_FORK_GGML_NORM_Q8";           // T63
int failures                  = 0;

#define CHECK_CUDA(call)                                                                          \
    do {                                                                                          \
        const cudaError_t status_ = (call);                                                       \
        if (status_ != cudaSuccess) {                                                             \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(status_)); \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

struct Device {
    void* p = nullptr;
    explicit Device(std::size_t bytes) { CHECK_CUDA(cudaMalloc(&p, bytes)); CHECK_CUDA(cudaMemset(p, 0, bytes)); }
    ~Device() { (void)cudaFree(p); }
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
    template <class T> T* as() const { return static_cast<T*>(p); }
};

std::vector<std::uint8_t> download(const void* p, std::size_t bytes) {
    std::vector<std::uint8_t> out(bytes);
    CHECK_CUDA(cudaMemcpy(out.data(), p, bytes, cudaMemcpyDeviceToHost));
    return out;
}

std::uint16_t half_bits(float value) {
    const __half h = __float2half_rn(value);
    std::uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
}

// Random superblocks with finite scales (as the T62/T63 test makes them).
std::vector<std::uint8_t> random_blocks(GgmlType type, int rows, int k, std::mt19937& rng) {
    const std::size_t block = gg::block_bytes(type);
    const std::size_t count = static_cast<std::size_t>(rows) * (k / gg::QK_K);
    std::vector<std::uint8_t> bytes(count * block);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> scale(1e-4f, 2e-3f);
    for (auto& b : bytes) { b = static_cast<std::uint8_t>(byte(rng)); }
    for (std::size_t i = 0; i < count; ++i) {
        std::uint8_t* base = bytes.data() + i * block;
        const std::uint16_t d = half_bits(scale(rng)), m = half_bits(scale(rng));
        if (type == GgmlType::Q6_K) {
            std::memcpy(base + offsetof(gg::block_q6_K, d), &d, 2);
        } else {
            std::memcpy(base, &d, 2);
            std::memcpy(base + 2, &m, 2);
        }
    }
    return bytes;
}

std::unique_ptr<Device> random_weight(GgmlType type, int rows, int k, std::mt19937& rng) {
    const auto bytes = random_blocks(type, rows, k, rng);
    auto out = std::make_unique<Device>(bytes.size());
    CHECK_CUDA(cudaMemcpy(out->p, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    return out;
}

sinfer::QType qtype_of(GgmlType type) {
    switch (type) {
    case GgmlType::Q4_K: return sinfer::QType::Q4_K;
    case GgmlType::Q5_K: return sinfer::QType::Q5_K;
    default: return sinfer::QType::Q6_K;
    }
}

// Device-resident K-quant weight [rows, k], built as the artifact loader builds a GgmlBlocks object
// (as test-fork-ggml-decode-fusion.cpp builds it).
struct GgmlWeight {
    std::unique_ptr<Device> blocks;
    sinfer::Weight w{};
    GgmlWeight(GgmlType type, int rows, int k, std::mt19937& rng) {
        const auto bytes = random_blocks(type, rows, k, rng);
        blocks = std::make_unique<Device>(bytes.size());
        CHECK_CUDA(cudaMemcpy(blocks->p, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
        const std::int32_t values = gg::block_values(type);
        w.payload         = blocks->p;
        w.payload_bytes   = bytes.size();
        w.qtype           = qtype_of(type);
        w.group_size      = static_cast<std::uint32_t>(values);
        w.ndim            = 2;
        w.qdata           = blocks->p;
        w.n               = rows;
        w.k               = k;
        w.group           = values;
        w.layout          = sinfer::QuantLayout::GgmlBlocks;
        w.scale_dtype     = sinfer::DType::FP16;
        w.shape[0]        = rows;
        w.shape[1]        = k;
        w.padded_shape[0] = rows;
        w.padded_shape[1] = k;
    }
};

std::unique_ptr<Device> random_bf16(std::size_t n, float spread, std::mt19937& rng) {
    std::normal_distribution<float> value(0.0f, spread);
    std::vector<__nv_bfloat16> host(n);
    for (auto& v : host) { v = __float2bfloat16_rn(value(rng)); }
    auto out = std::make_unique<Device>(n * 2);
    CHECK_CUDA(cudaMemcpy(out->p, host.data(), n * 2, cudaMemcpyHostToDevice));
    return out;
}

struct Case {
    int d, ffn, tokens;
    bool unit_offset;
};

// swiglu_decode takes a mixed gate/up pair at most 4 columns wide; wider cases use one format.
GgmlType up_type(const Case& c) { return c.tokens > 4 ? GgmlType::Q4_K : GgmlType::Q5_K; }

// One case's buffers and weights; run() enqueues the chain on `stream`.
struct Chain {
    Case c;
    std::unique_ptr<Device> h0, h, n, q, kv, s, gain_attn, gain_mlp, planes;
    std::unique_ptr<Device> wq, wkv, wo, wg, wu, wd;
    std::size_t planes_bytes = 0;

    Chain(const Case& cs, std::mt19937& rng) : c(cs) {
        const std::size_t ht = static_cast<std::size_t>(c.d) * c.tokens;
        h0        = random_bf16(ht, 1.0f, rng);
        h         = std::make_unique<Device>(ht * 2);
        n         = std::make_unique<Device>(ht * 2);
        q         = std::make_unique<Device>(ht * 2);
        kv        = std::make_unique<Device>(static_cast<std::size_t>(c.d / 4) * c.tokens * 2);
        s         = std::make_unique<Device>(static_cast<std::size_t>(c.ffn) * c.tokens * 2);
        gain_attn = random_bf16(c.d, 0.3f, rng);
        gain_mlp  = random_bf16(c.d, 0.3f, rng);
        wq        = random_weight(GgmlType::Q4_K, c.d, c.d, rng);
        wkv       = random_weight(GgmlType::Q6_K, c.d / 4, c.d, rng);
        wo        = random_weight(GgmlType::Q5_K, c.d, c.d, rng);
        wg        = random_weight(GgmlType::Q4_K, c.ffn, c.d, rng);
        wu        = random_weight(up_type(c), c.ffn, c.d, rng);
        wd        = random_weight(GgmlType::Q6_K, c.d, c.ffn, rng);
        planes_bytes = std::max(gg::linear_workspace_bytes(c.ffn, c.d, c.tokens),
                                gg::linear_workspace_bytes(c.d, c.ffn, c.tokens)) + 256;
        planes = std::make_unique<Device>(planes_bytes);
    }

    void norm(const Device& gain, cudaStream_t stream) const {
        sinfer::Tensor x(h->p, sinfer::DType::BF16, {c.d, c.tokens});
        sinfer::Tensor w(gain.p, sinfer::DType::BF16, {c.d});
        sinfer::Tensor out(n->p, sinfer::DType::BF16, {c.d, c.tokens});
        sinfer::ops::rmsnorm(x, w, 1e-6f, c.unit_offset, out, stream);
    }

    void run(cudaStream_t stream) const {
        const std::size_t ht = static_cast<std::size_t>(c.d) * c.tokens * 2;
        CHECK_CUDA(cudaMemcpyAsync(h->p, h0->p, ht, cudaMemcpyDeviceToDevice, stream));
        for (int layer = 0; layer < 2; ++layer) {
            norm(*gain_attn, stream);
            gg::linear_launch(GgmlType::Q4_K, wq->p, c.d, c.d, n->as<__nv_bfloat16>(), c.tokens,
                              q->as<__nv_bfloat16>(), planes->p, planes_bytes, stream);
            gg::linear_launch(GgmlType::Q6_K, wkv->p, c.d / 4, c.d, n->as<__nv_bfloat16>(), c.tokens,
                              kv->as<__nv_bfloat16>(), planes->p, planes_bytes, stream);
            gg::linear_add_launch(GgmlType::Q5_K, wo->p, c.d, c.d, q->as<__nv_bfloat16>(), c.tokens,
                                  h->as<__nv_bfloat16>(), planes->p, planes_bytes, stream);
            norm(*gain_mlp, stream);
            gg::swiglu_decode_launch(GgmlType::Q4_K, wg->p, up_type(c), wu->p, c.ffn, c.d,
                                     n->as<__nv_bfloat16>(), c.tokens, s->as<__nv_bfloat16>(),
                                     planes->p, planes_bytes, stream);
            gg::linear_add_launch(GgmlType::Q6_K, wd->p, c.d, c.ffn, s->as<__nv_bfloat16>(), c.tokens,
                                  h->as<__nv_bfloat16>(), planes->p, planes_bytes, stream);
        }
    }

    std::vector<std::uint8_t> outputs() const {
        auto out = download(h->p, static_cast<std::size_t>(c.d) * c.tokens * 2);
        const auto k = download(kv->p, static_cast<std::size_t>(c.d / 4) * c.tokens * 2);
        out.insert(out.end(), k.begin(), k.end());
        return out;
    }
};

// The same two layers through the call sites T62 and T63 hook: q and kv as one
// ggml_linear_projections call, gate/up as one stacked K-quant weight through ggml_swiglu, each
// behind its norm inside a NormQ8Window (which is closed, so plain ops::rmsnorm, with T63 off).
struct FusedChain {
    Case c;
    std::unique_ptr<Device> h0, h, n, q, kv, s, gain_attn, gain_mlp, planes;
    std::unique_ptr<GgmlWeight> wq, wkv, wgu;
    std::unique_ptr<Device> wo, wd;
    std::size_t planes_bytes = 0;
    std::unique_ptr<sinfer::WorkspaceArena> workspace;

    FusedChain(const Case& cs, std::mt19937& rng) : c(cs) {
        const std::size_t ht = static_cast<std::size_t>(c.d) * c.tokens;
        h0        = random_bf16(ht, 1.0f, rng);
        h         = std::make_unique<Device>(ht * 2);
        n         = std::make_unique<Device>(ht * 2);
        q         = std::make_unique<Device>(ht * 2);
        kv        = std::make_unique<Device>(static_cast<std::size_t>(c.d / 4) * c.tokens * 2);
        s         = std::make_unique<Device>(static_cast<std::size_t>(c.ffn) * c.tokens * 2);
        gain_attn = random_bf16(c.d, 0.3f, rng);
        gain_mlp  = random_bf16(c.d, 0.3f, rng);
        wq        = std::make_unique<GgmlWeight>(GgmlType::Q4_K, c.d, c.d, rng);
        wkv       = std::make_unique<GgmlWeight>(GgmlType::Q6_K, c.d / 4, c.d, rng);
        wo        = random_weight(GgmlType::Q5_K, c.d, c.d, rng);
        wgu       = std::make_unique<GgmlWeight>(GgmlType::Q4_K, 2 * c.ffn, c.d, rng);
        wd        = random_weight(GgmlType::Q6_K, c.d, c.ffn, rng);
        planes_bytes = gg::linear_workspace_bytes(c.d, c.ffn, c.tokens) + 256;
        planes       = std::make_unique<Device>(planes_bytes);
        workspace    = std::make_unique<sinfer::WorkspaceArena>(std::size_t{16} << 20);
    }

    // residual -> norm (T63's fused norm when the window arms it), as ResidualHooks run it.
    void norm(const Device& gain, cudaStream_t stream) const {
        sinfer::Tensor x(h->p, sinfer::DType::BF16, {c.d, c.tokens});
        sinfer::Tensor w(gain.p, sinfer::DType::BF16, {c.d});
        sinfer::Tensor out(n->p, sinfer::DType::BF16, {c.d, c.tokens});
        if (!fusion::rmsnorm_q8(x, w, 1e-6f, c.unit_offset, out, stream)) {
            sinfer::ops::rmsnorm(x, w, 1e-6f, c.unit_offset, out, stream);
        }
    }

    void run(cudaStream_t stream) const {
        const std::size_t ht = static_cast<std::size_t>(c.d) * c.tokens * 2;
        CHECK_CUDA(cudaMemcpyAsync(h->p, h0->p, ht, cudaMemcpyDeviceToDevice, stream));
        sinfer::Tensor tn(n->p, sinfer::DType::BF16, {c.d, c.tokens});
        sinfer::Tensor tq(q->p, sinfer::DType::BF16, {c.d, c.tokens});
        sinfer::Tensor tkv(kv->p, sinfer::DType::BF16, {c.d / 4, c.tokens});
        sinfer::Tensor ts(s->p, sinfer::DType::BF16, {c.ffn, c.tokens});
        for (int layer = 0; layer < 2; ++layer) {
            {
                fusion::NormQ8Window window(true);
                norm(*gain_attn, stream);
                const sinfer::ops::LinearProjection projections[] = {{wq->w, tq}, {wkv->w, tkv}};
                gg::ggml_linear_projections(tn, std::span<const sinfer::ops::LinearProjection>(projections),
                                            workspace.get(), stream);
                window.close();
            }
            gg::linear_add_launch(GgmlType::Q5_K, wo->p, c.d, c.d, q->as<__nv_bfloat16>(), c.tokens,
                                  h->as<__nv_bfloat16>(), planes->p, planes_bytes, stream);
            {
                fusion::NormQ8Window window(true);
                norm(*gain_mlp, stream);
                expect(gg::ggml_swiglu(tn, wgu->w, ts, *workspace, stream), "ggml_swiglu takes the GGUF pair");
                window.close();
            }
            gg::linear_add_launch(GgmlType::Q6_K, wd->p, c.d, c.ffn, s->as<__nv_bfloat16>(), c.tokens,
                                  h->as<__nv_bfloat16>(), planes->p, planes_bytes, stream);
        }
    }

    std::vector<std::uint8_t> outputs() const {
        auto out = download(h->p, static_cast<std::size_t>(c.d) * c.tokens * 2);
        const auto k = download(kv->p, static_cast<std::size_t>(c.d / 4) * c.tokens * 2);
        out.insert(out.end(), k.begin(), k.end());
        return out;
    }
};

// Widths: 2048 plain (d2048 kernel), 2048 offset and 1024 (CTA 256), 4096 and 5120 (CTA 512), 768
// (CTA 128). FFN widths keep the gate/up pair under swiglu_decode's 64 MiB limit at one token.
// 1024 at 4 columns takes the dense twin for every projection (rows <= 4096); 2048 at 8 columns the
// d2048 and q8 twins beside dense_i8 and the SwiGLU tile.
const Case kCases[] = {
    {2048, 5632, 1, false}, {2048, 5632, 2, true}, {1024, 3584, 1, true}, {1024, 3584, 3, false},
    {4096, 8192, 1, true},  {4096, 8192, 2, false}, {5120, 6144, 1, false}, {768, 2048, 1, true},
    {1024, 3584, 4, false}, {2048, 5632, 8, false},
};

// The fused chain: T63's d2048 kernel (2048 plain) and CTA kernels (4096 offset: 512; 1024: 256),
// T62's ranges launch over q and kv at 1, 2 and 4 columns.
const Case kFusedCases[] = {
    {2048, 5632, 1, false}, {4096, 8192, 2, true}, {1024, 3584, 4, false},
};

// Eager run, then 16 graph replays each compared with it, then 16 back-to-back replays compared
// once; appends the eager bytes.
template <class C>
void run_case(const C& chain, cudaStream_t stream, std::vector<std::uint8_t>& emitted) {
    chain.run(stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    const auto eager = chain.outputs();
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    chain.run(stream);
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    for (int replay = 0; replay < 16; ++replay) {
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        expect(chain.outputs() == eager, "a graph replay equals the eager run bit for bit");
    }
    // Back to back without a host synchronisation in between: each replay starts by resetting h.
    for (int replay = 0; replay < 16; ++replay) { CHECK_CUDA(cudaGraphLaunch(exec, stream)); }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    expect(chain.outputs() == eager, "back-to-back replays equal the eager run bit for bit");
    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    emitted.insert(emitted.end(), eager.begin(), eager.end());
}

int emit(const char* path) {
    std::mt19937 rng(20261222);
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::vector<std::uint8_t> emitted;
    for (const Case& c : kCases) { run_case(Chain(c, rng), stream, emitted); }
    for (const Case& c : kFusedCases) { run_case(FusedChain(c, rng), stream, emitted); }
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(emitted.data()), static_cast<std::streamsize>(emitted.size()));
    const pdl::LaunchCounts counts = pdl::launch_counts();
    std::printf("launches");
    for (int kind = 0; kind < pdl::kKinds; ++kind) {
        std::printf(" k%d=%llu", kind, static_cast<unsigned long long>(counts.by_kind[kind]));
    }
    const fusion::LaunchCounts fused = fusion::launch_counts();
    std::printf(" ranges=%llu norms=%llu\n", static_cast<unsigned long long>(fused.ranges),
                static_cast<unsigned long long>(fused.norms));
    return file.good() && failures == 0 ? 0 : 1;
}

struct ChildResult {
    bool ok = false;
    std::vector<std::uint8_t> bytes;
    unsigned long long by_kind[pdl::kKinds] = {};
    unsigned long long ranges = 0, norms = 0; // T62's and T63's fused launches, dependent or not
};

// Runs this binary with --emit, T89 at `value` and T62 and T63 both at `fused` (environment
// otherwise inherited).
ChildResult run_child(const char* value, const char* fused) {
    ChildResult result;
    char self[4096];
    const ssize_t length = readlink("/proc/self/exe", self, sizeof self - 1);
    if (length <= 0) { return result; }
    self[length] = '\0';
    const char* tmp = std::getenv("TMPDIR");
    std::string pattern_text = std::string(tmp != nullptr && *tmp != '\0' ? tmp : "/tmp") +
                               "/sinfer_fork_decode_pdl_XXXXXX";
    std::vector<char> pattern_storage(pattern_text.begin(), pattern_text.end());
    pattern_storage.push_back('\0');
    char* pattern = pattern_storage.data();
    const int fd  = mkstemp(pattern);
    if (fd < 0) { return result; }
    close(fd);
    const std::string output = std::string(pattern) + ".log";
    const std::string settings[][2] = {{kSwitch, value}, {kProjections, fused}, {kNormQ8, fused}};
    std::vector<std::string> env_storage;
    for (char** e = environ; *e != nullptr; ++e) {
        bool replaced = false;
        for (const auto& setting : settings) {
            const std::string prefix = setting[0] + "=";
            replaced = replaced || std::strncmp(*e, prefix.c_str(), prefix.size()) == 0;
        }
        if (!replaced) { env_storage.emplace_back(*e); }
    }
    for (const auto& setting : settings) { env_storage.push_back(setting[0] + "=" + setting[1]); }
    std::vector<char*> envp;
    for (auto& e : env_storage) { envp.push_back(e.data()); }
    envp.push_back(nullptr);
    std::string flag = "--emit", target = pattern;
    char* argv[] = {self, flag.data(), target.data(), nullptr};
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, 1, output.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    pid_t pid = 0;
    const int spawned = posix_spawn(&pid, self, &actions, nullptr, argv, envp.data());
    posix_spawn_file_actions_destroy(&actions);
    int status = 0;
    if (spawned == 0 && waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        std::ifstream file(pattern, std::ios::binary);
        result.bytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
        std::ifstream log(output);
        std::string word;
        while (log >> word) {
            int kind = 0;
            unsigned long long n = 0;
            if (std::sscanf(word.c_str(), "k%d=%llu", &kind, &n) == 2 && kind >= 0 && kind < pdl::kKinds) {
                result.by_kind[kind] = n;
            }
            std::sscanf(word.c_str(), "ranges=%llu", &result.ranges);
            std::sscanf(word.c_str(), "norms=%llu", &result.norms);
        }
        result.ok = !result.bytes.empty();
    } else {
        std::ifstream log(output);
        std::fprintf(stderr, "child %s=%s %s=%s failed:\n%s\n", kSwitch, value, kProjections, fused,
                     std::string(std::istreambuf_iterator<char>(log), std::istreambuf_iterator<char>()).c_str());
    }
    std::remove(pattern);
    std::remove(output.c_str());
    return result;
}

} // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("skipped: no CUDA device");
        return 77;
    }
    if (argc == 3 && std::strcmp(argv[1], "--emit") == 0) { return emit(argv[2]); }
    int major = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
    // Below sm_90 (or with SUROGATE_SERVE_NO_PDL) the switch stays off: nothing to count.
    const bool supported = major >= 9 && std::getenv("SUROGATE_SERVE_NO_PDL") == nullptr;
    const pdl::Kind twins[] = {pdl::Kind::RmsNormCta, pdl::Kind::RmsNormD2048, pdl::Kind::Q8Planes,
                               pdl::Kind::DenseDecode, pdl::Kind::SwigluDecode};
    const pdl::Kind fused_kinds[] = {pdl::Kind::FusedRanges, pdl::Kind::FusedNormQ8};
    const ChildResult reference = run_child("0", "0");
    expect(reference.ok, "the child with every switch off ran, and its graph replays equal its eager run");
    struct Setting { const char* t89; const char* fused; };
    for (const Setting setting : {Setting{"0", "0"}, Setting{"1", "0"}, Setting{"0", "1"}, Setting{"1", "1"}}) {
        const bool t89 = setting.t89[0] == '1', fused = setting.fused[0] == '1';
        const ChildResult child = (t89 || fused) ? run_child(setting.t89, setting.fused) : reference;
        std::fprintf(stderr, "T89=%s T62+T63=%s: fused ranges %llu, fused norms %llu; dependent launches",
                     setting.t89, setting.fused, child.ranges, child.norms);
        for (int kind = 0; kind < pdl::kKinds; ++kind) { std::fprintf(stderr, " k%d=%llu", kind, child.by_kind[kind]); }
        std::fprintf(stderr, "\n");
        expect(child.ok, "the child ran, and each of its graph replays equals its eager run");
        expect(child.bytes == reference.bytes, "every output equals the all-off child's bit for bit");
        expect((child.ranges > 0) == fused && (child.norms > 0) == fused,
               "T62 and T63 launch their fused kernels exactly when their switches are on");
        for (const pdl::Kind kind : twins) {
            const auto n = child.by_kind[static_cast<int>(kind)];
            expect(t89 && supported ? n > 0 : n == 0, "every twin kind is a dependent launch exactly when T89 is on");
        }
        for (const pdl::Kind kind : fused_kinds) {
            const auto n = child.by_kind[static_cast<int>(kind)];
            expect(t89 && fused && supported ? n > 0 : n == 0,
                   "T62's and T63's Dependent instantiations launch exactly when T89 and their switches are on");
        }
    }
    if (failures != 0) {
        std::fprintf(stderr, "%d failures\n", failures);
        return 1;
    }
    std::puts("ok");
    return 0;
}
