// GPU cases for the two-strip fused Gated DeltaNet prefill (ledger T144).
//
// The twin must give upstream's fused kernel's bits: on the same inputs, surogate_fork::gdn_fused_strips::launch and
// upstream's chunked::launch_fused write `out` and the end state, and every bf16 word must match. Shapes: the 9B's and
// the 35B's 16 Q/K heads with 32 value heads, the 27B's 48 and the 0.8B's 16, whole chunks and a partial last chunk
// (valid_tokens < L, the zero-filled tail), one token, 64 chunks, and the end state written in place
// (state_in == state_out, as the serve engine runs it). Inputs: Gaussian Q and K scaled to about unit rows, Gaussian
// V, log decays in [-0.6, 0], update gates in (0, 1), a Gaussian start state; one case with strong decays
// (g down to -8) where exp(gc_t - gc_s) spans many binades.
//
// It also reports the switch the process sees and whether the hook would pick the twin on this device (2 H_v <= SMs).
// fork/native/cmake/fork_native.cmake builds it as sinfer_gdn_fused_strips_test beside sinfer_gated_delta_net_test,
// and ctest runs upstream's sinfer_gated_delta_net_test once more with SUROGATE_SERVE_GDN_PREFILL=fused and
// SUROGATE_FORK_SERVE_GDN_FUSED_STRIPS=2 (the hook in chunked/launch.cu). Exit 77 without a CUDA device.

#include "ops/linear_attention/gated_delta_net/chunked/launch.h"
#include "surogate_fork/gdn_fused_strips.h"
#include "surogate_fork/gdn_fused_strips_launch.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace chunked = sinfer::ops::detail::gated_delta_net::chunked;
namespace strips = surogate_fork::gdn_fused_strips;

namespace {

constexpr int kD = 128;

struct Case {
    const char* name;
    int H_qk, H_v, L, valid;
    bool in_place;
    float g_min;
    std::uint32_t seed;
};

std::uint16_t bf16_bits(float x) {
    const __nv_bfloat16 b = __float2bfloat16(x);
    std::uint16_t bits;
    std::memcpy(&bits, &b, sizeof bits);
    return bits;
}

#define CHECK_CUDA(expr)                                                                                       \
    do {                                                                                                       \
        const cudaError_t e = (expr);                                                                          \
        if (e != cudaSuccess) {                                                                                \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #expr, cudaGetErrorString(e));          \
            std::exit(1);                                                                                      \
        }                                                                                                      \
    } while (0)

template <class T>
T* upload(const std::vector<T>& host) {
    T* p = nullptr;
    CHECK_CUDA(cudaMalloc(&p, host.size() * sizeof(T) + 16));
    CHECK_CUDA(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

template <class T>
std::vector<T> download(const T* p, std::size_t n) {
    std::vector<T> host(n);
    CHECK_CUDA(cudaMemcpy(host.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}

struct Run {
    std::vector<std::uint16_t> out, state;
};

// One launch of `which` (false: upstream's kernel, true: the twin) on freshly uploaded inputs.
Run run(const Case& c, bool twin) {
    std::mt19937 rng(c.seed);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    const float row_scale = 1.0f / std::sqrt(static_cast<float>(kD));
    std::vector<std::uint16_t> q(static_cast<std::size_t>(c.L) * c.H_qk * kD);
    std::vector<std::uint16_t> k(q.size());
    for (auto& x : q) x = bf16_bits(gauss(rng) * row_scale);
    for (auto& x : k) x = bf16_bits(gauss(rng) * row_scale);
    std::vector<std::uint16_t> v(static_cast<std::size_t>(c.valid) * c.H_v * kD);
    for (auto& x : v) x = bf16_bits(gauss(rng));
    std::vector<float> g(static_cast<std::size_t>(c.valid) * c.H_v), beta(g.size());
    for (auto& x : g) x = c.g_min * unit(rng);
    for (auto& x : beta) x = 0.02f + 0.96f * unit(rng);
    std::vector<std::uint16_t> state(static_cast<std::size_t>(c.H_v) * kD * kD);
    for (auto& x : state) x = bf16_bits(0.3f * gauss(rng));

    auto* dq = upload(q);
    auto* dk = upload(k);
    auto* dv = upload(v);
    auto* dg = upload(g);
    auto* db = upload(beta);
    auto* ds_in = upload(state);
    std::uint16_t* ds_out = ds_in;
    if (!c.in_place) {
        ds_out = upload(std::vector<std::uint16_t>(state.size(), 0x7fc1));
    }
    auto* dout = upload(std::vector<std::uint16_t>(v.size(), 0x7fc1));

    chunked::fused_config cfg{};
    cfg.H_qk = c.H_qk;
    cfg.H_v = c.H_v;
    cfg.L = c.L;
    cfg.q = reinterpret_cast<const __nv_bfloat16*>(dq);
    cfg.k = reinterpret_cast<const __nv_bfloat16*>(dk);
    cfg.v = reinterpret_cast<const __nv_bfloat16*>(dv);
    cfg.g = dg;
    cfg.beta = db;
    cfg.state_in = reinterpret_cast<const __nv_bfloat16*>(ds_in);
    cfg.state_out = reinterpret_cast<__nv_bfloat16*>(ds_out);
    cfg.out = reinterpret_cast<__nv_bfloat16*>(dout);
    cfg.scale = row_scale;
    cfg.valid_tokens = c.valid;
    CHECK_CUDA(twin ? strips::launch(cfg) : chunked::launch_fused(cfg));
    CHECK_CUDA(cudaDeviceSynchronize());

    Run r{download(dout, v.size()), download(ds_out, state.size())};
    for (void* p : {static_cast<void*>(dq), static_cast<void*>(dk), static_cast<void*>(dv), static_cast<void*>(dg),
                    static_cast<void*>(db), static_cast<void*>(ds_in), static_cast<void*>(dout)}) {
        cudaFree(p);
    }
    if (!c.in_place) cudaFree(ds_out);
    return r;
}

int compare(const char* name, const char* what, const std::vector<std::uint16_t>& a,
            const std::vector<std::uint16_t>& b) {
    std::size_t bad = 0, first = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            if (bad == 0) first = i;
            ++bad;
        }
    }
    if (bad != 0) {
        std::printf("FAIL %s %s: %zu of %zu words differ (first at %zu: 0x%04x vs 0x%04x)\n", name, what, bad,
                    a.size(), first, a[first], b[first]);
        return 1;
    }
    return 0;
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const Case cases[] = {
        {"9b 32 value heads, 4 chunks", 16, 32, 256, 256, false, -0.6f, 14401u},
        {"9b partial last chunk", 16, 32, 320, 301, false, -0.6f, 14402u},
        {"9b in place, 64 chunks", 16, 32, 4096, 4096, true, -0.6f, 14403u},
        {"27b 48 value heads", 16, 48, 192, 150, true, -0.6f, 14404u},
        {"08b 16 value heads, one token", 16, 16, 64, 1, false, -0.6f, 14405u},
        {"9b strong decays", 16, 32, 256, 256, false, -8.0f, 14406u},
    };
    int failures = 0;
    for (const Case& c : cases) {
        const Run up = run(c, false);
        const Run tw = run(c, true);
        const int f = compare(c.name, "out", up.out, tw.out) + compare(c.name, "state", up.state, tw.state);
        if (f == 0) std::printf("ok   %s\n", c.name);
        failures += f;
    }
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    const char* env = std::getenv(strips::kSwitch);
    std::printf("switch %s=%s; on this device (%d SMs) the hook picks the twin for H_v <= %d\n", strips::kSwitch,
                env ? env : "(unset)", sms, sms / strips::kStrips);
    if (failures == 0) std::printf("OK T144 cases\n");
    return failures == 0 ? 0 : 1;
}
