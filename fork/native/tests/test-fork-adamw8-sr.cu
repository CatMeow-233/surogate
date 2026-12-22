// Stochastic rounding of the BF16 master in the flash 8-bit AdamW (fork ledger T70).
// Built into integration-tests by fork/native/cmake/fork_native.cmake; needs a CUDA GPU, skipped otherwise. The CPU
// side is fork/patches/tests/native/test_adamw8_sr_master.py. Each case runs the FP32 instantiation of the same
// kernel on the same (BF16-valued) inputs to get the FP32 value the BF16 store rounds, then requires:
//   - null key (switch off): the BF16 master is the round-to-nearest of that value and the 8-bit states are
//     identical to the FP32 run's (upstream's behaviour);
//   - a key: every BF16 element is bf16_bits_stochastic(value, element_noise(key, step, element)) bit for bit,
//     the states are again identical, and an element whose update is zero is not moved;
//   - graphs: one captured launch that reads opt_params / opt_step from the device, replayed with opt_step 5 and
//     then 6 from the same start, gives the eager results of steps 5 and 6 (fresh noise per replay, keyed on the
//     step, so a resume that restores the step draws the same noise);
//   - LoRA: the multi-tensor kernel with a key rounds tensor t with tensor_salt(kLoraSalt, t).
// This relies on the FP32 and BF16 instantiations computing the FP32 update with the same arithmetic (same source,
// 465 FP32 instructions in each sm_120a instantiation; only the RN one adds its 4 F2FP conversions). If a case fails
// only on the value comparison and not on the states, report the first mismatching element.
#include <catch2/catch_test_macros.hpp>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include "kernels/kernels.h"
#include "surogate_fork/adamw8_sr_master.h"

namespace {

namespace sr = surogate_fork::bf16_sr;

void require_cuda(cudaError_t status) {
    REQUIRE(status == cudaSuccess);
}

bool have_gpu() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

template <typename T>
struct Buffer {
    T* ptr = nullptr;
    size_t count = 0;
    explicit Buffer(size_t n)
        : count(n) {
        require_cuda(cudaMalloc(&ptr, n * sizeof(T)));
    }
    ~Buffer() {
        cudaFree(ptr);
    }
    void put(const std::vector<T>& v) {
        require_cuda(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> out(count);
        require_cuda(cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

uint16_t bits_of(nv_bfloat16 x) {
    uint16_t b;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}

uint32_t bits_of(float x) {
    uint32_t b;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}

/// One optimizer state (int8 m, uint8 v, FP16 scales) of n elements.
struct State {
    Buffer<signed char> s1;
    Buffer<unsigned char> s2;
    Buffer<half> c1, c2;
    explicit State(size_t n)
        : s1(n),
          s2(n),
          c1(optimizers::flash_adamw8bit_num_scales(n)),
          c2(optimizers::flash_adamw8bit_num_scales(n)) {
        optimizers::init_flash_adamw8bit_state(s1.ptr, s2.ptr, c1.ptr, c2.ptr, n, nullptr);
        require_cuda(cudaDeviceSynchronize());
    }
    bool same_as(const State& o) const {
        const auto a1 = s1.get(), b1 = o.s1.get();
        const auto a2 = s2.get(), b2 = o.s2.get();
        const auto ac = c1.get(), bc = o.c1.get(), ad = c2.get(), bd = o.c2.get();
        return a1 == b1 && a2 == b2 && std::memcmp(ac.data(), bc.data(), ac.size() * sizeof(half)) == 0 &&
               std::memcmp(ad.data(), bd.data(), ad.size() * sizeof(half)) == 0;
    }
};

/// BF16-valued weights and gradients; every 97th gradient is zero (those weights must not move: m and v start at
/// zero, so their update is zero at the first step).
struct Inputs {
    std::vector<nv_bfloat16> p, g;
    std::vector<float> p32, g32;
    explicit Inputs(size_t n, uint32_t seed)
        : p(n),
          g(n),
          p32(n),
          g32(n) {
        std::mt19937 gen(seed);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        for (size_t i = 0; i < n; ++i) {
            p[i] = __float2bfloat16(normal(gen) * 0.02f);
            g[i] = __float2bfloat16(i % 97 == 0 ? 0.0f : normal(gen) * 1e-3f);
            p32[i] = __bfloat162float(p[i]);
            g32[i] = __bfloat162float(g[i]);
        }
    }
};

constexpr float kLr = 1e-5f, kB1 = 0.9f, kB2 = 0.999f, kEps = 1e-8f, kWd = 0.0f;

/// The FP32 instantiation: the values the BF16 store rounds, and its states.
std::vector<float> fp32_values(const Inputs& in, int step, State& st) {
    const size_t n = in.p.size();
    Buffer<float> p(n), g(n);
    p.put(in.p32);
    g.put(in.g32);
    optimizers::flash_adamw_update_8bit(p.ptr,
                                        g.ptr,
                                        st.s1.ptr,
                                        st.s2.ptr,
                                        st.c1.ptr,
                                        st.c2.ptr,
                                        n,
                                        kLr,
                                        kB1,
                                        kB2,
                                        step,
                                        kEps,
                                        kWd,
                                        nullptr,
                                        nullptr,
                                        nullptr,
                                        nullptr);
    require_cuda(cudaDeviceSynchronize());
    return p.get();
}

std::vector<nv_bfloat16> bf16_run(const Inputs& in, int step, State& st, const sr::MasterSrKey* key) {
    const size_t n = in.p.size();
    Buffer<nv_bfloat16> p(n), g(n);
    p.put(in.p);
    g.put(in.g);
    sr::update_bf16(p.ptr,
                    g.ptr,
                    st.s1.ptr,
                    st.s2.ptr,
                    st.c1.ptr,
                    st.c2.ptr,
                    n,
                    kLr,
                    kB1,
                    kB2,
                    step,
                    kEps,
                    kWd,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    key);
    require_cuda(cudaDeviceSynchronize());
    return p.get();
}

}  // namespace

TEST_CASE("flash 8-bit AdamW: the BF16 store rounds the FP32 update as specified", "[adamw8-sr][cuda]") {
    if (!have_gpu()) SKIP("no CUDA device");
    const size_t n = (size_t{1} << 20) + 1000;  // several grid-stride rounds and a partial tail block
    const Inputs in(n, 70);
    const sr::MasterSrKey key{17, sr::name_salt("model.layers.0.mlp.up_proj.weight"), 3u << 20};
    for (int step : {1, 2, 1000}) {
        State s32(n), s_rn(n), s_sr(n);
        const std::vector<float> x = fp32_values(in, step, s32);
        const std::vector<nv_bfloat16> rn = bf16_run(in, step, s_rn, nullptr);
        const std::vector<nv_bfloat16> st = bf16_run(in, step, s_sr, &key);
        REQUIRE(s_rn.same_as(s32));
        REQUIRE(s_sr.same_as(s32));
        size_t rn_bad = 0, sr_bad = 0, zero_moved = 0, rounded_up = 0;
        for (size_t i = 0; i < n; ++i) {
            if (bits_of(rn[i]) != bits_of(__float2bfloat16_rn(x[i]))) ++rn_bad;
            const uint16_t want =
                sr::bf16_bits_stochastic(x[i], sr::element_noise(key, static_cast<uint32_t>(step), i));
            if (bits_of(st[i]) != want) ++sr_bad;
            if (in.g32[i] == 0.0f && step == 1 && bits_of(st[i]) != bits_of(in.p[i])) ++zero_moved;
            rounded_up += bits_of(st[i]) != static_cast<uint16_t>(bits_of(x[i]) >> 16);
        }
        INFO("step " << step << ": " << rounded_up << " of " << n << " stores rounded up");
        REQUIRE(rn_bad == 0);
        REQUIRE(sr_bad == 0);
        REQUIRE(zero_moved == 0);
    }
}

TEST_CASE("flash 8-bit AdamW SR: graph replays key the noise on the device step", "[adamw8-sr][cuda]") {
    if (!have_gpu()) SKIP("no CUDA device");
    const size_t n = size_t{1} << 18;
    const Inputs in(n, 71);
    const sr::MasterSrKey key{0, sr::name_salt("model.embed_tokens.weight"), 0};
    // [lr, beta1, beta2, eps, weight decay]; the launch passes weight_decay 1, a scale on params[4] (as step_graph does)
    const float params_host[optimizers::FLASH_ADAMW_GRAPH_PARAM_COUNT] = {kLr, kB1, kB2, kEps, kWd};
    Buffer<float> params(optimizers::FLASH_ADAMW_GRAPH_PARAM_COUNT);
    Buffer<int> opt_step(1);
    require_cuda(cudaMemcpy(params.ptr, params_host, sizeof(params_host), cudaMemcpyHostToDevice));
    Buffer<nv_bfloat16> p(n), g(n);
    State st(n);
    g.put(in.g);
    cudaStream_t stream;
    require_cuda(cudaStreamCreate(&stream));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    require_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    sr::update_bf16(p.ptr,
                    g.ptr,
                    st.s1.ptr,
                    st.s2.ptr,
                    st.c1.ptr,
                    st.c2.ptr,
                    n,
                    0.0f,
                    0.0f,
                    0.0f,
                    1,
                    0.0f,
                    1.0f,
                    nullptr,
                    params.ptr,
                    opt_step.ptr,
                    stream,
                    &key);
    require_cuda(cudaStreamEndCapture(stream, &graph));
    require_cuda(cudaGraphInstantiate(&exec, graph, 0));
    std::vector<std::vector<nv_bfloat16>> replayed;
    for (int step : {5, 6}) {
        State fresh(n);
        require_cuda(cudaMemcpy(st.s1.ptr, fresh.s1.ptr, n, cudaMemcpyDeviceToDevice));
        require_cuda(cudaMemcpy(st.s2.ptr, fresh.s2.ptr, n, cudaMemcpyDeviceToDevice));
        require_cuda(cudaMemcpy(st.c1.ptr, fresh.c1.ptr, fresh.c1.count * sizeof(half), cudaMemcpyDeviceToDevice));
        require_cuda(cudaMemcpy(st.c2.ptr, fresh.c2.ptr, fresh.c2.count * sizeof(half), cudaMemcpyDeviceToDevice));
        p.put(in.p);
        require_cuda(cudaMemcpy(opt_step.ptr, &step, sizeof(step), cudaMemcpyHostToDevice));
        require_cuda(cudaGraphLaunch(exec, stream));
        require_cuda(cudaStreamSynchronize(stream));
        replayed.push_back(p.get());
        State eager_state(n);
        const std::vector<nv_bfloat16> eager = bf16_run(in, step, eager_state, &key);
        REQUIRE(std::memcmp(eager.data(), replayed.back().data(), n * sizeof(nv_bfloat16)) == 0);
    }
    REQUIRE(std::memcmp(replayed[0].data(), replayed[1].data(), n * sizeof(nv_bfloat16)) != 0);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
}

TEST_CASE("flash 8-bit AdamW SR: the LoRA multi-tensor kernel salts each tensor", "[adamw8-sr][cuda]") {
    if (!have_gpu()) SKIP("no CUDA device");
    const std::vector<int> sizes = {4096, 32 * 1000, 64, 65536};
    std::vector<int> offsets;
    size_t total = 0;
    for (int s : sizes) {
        offsets.push_back(static_cast<int>(total));
        total += (static_cast<size_t>(s) + 31) / 32 * 32;
    }
    const sr::MasterSrKey key{5, sr::kLoraSalt, 0};
    const int step = 3;
    std::vector<Inputs> ins;
    for (size_t t = 0; t < sizes.size(); ++t)
        ins.emplace_back(sizes[t], 80 + static_cast<uint32_t>(t));
    auto run = [&](bool bf16,
                   const sr::MasterSrKey* k,
                   std::vector<std::vector<float>>& out32,
                   std::vector<std::vector<nv_bfloat16>>& out16) {
        State st(total);
        std::vector<void*> pp, gg;
        std::vector<std::unique_ptr<Buffer<float>>> p32, g32;
        std::vector<std::unique_ptr<Buffer<nv_bfloat16>>> p16, g16;
        for (size_t t = 0; t < sizes.size(); ++t) {
            if (bf16) {
                p16.emplace_back(new Buffer<nv_bfloat16>(sizes[t]));
                g16.emplace_back(new Buffer<nv_bfloat16>(sizes[t]));
                p16.back()->put(ins[t].p);
                g16.back()->put(ins[t].g);
                pp.push_back(p16.back()->ptr);
                gg.push_back(g16.back()->ptr);
            } else {
                p32.emplace_back(new Buffer<float>(sizes[t]));
                g32.emplace_back(new Buffer<float>(sizes[t]));
                p32.back()->put(ins[t].p32);
                g32.back()->put(ins[t].g32);
                pp.push_back(p32.back()->ptr);
                gg.push_back(g32.back()->ptr);
            }
        }
        Buffer<void*> dp(pp.size()), dg(gg.size());
        Buffer<int> dsizes(sizes.size()), doffs(offsets.size());
        dp.put(pp);
        dg.put(gg);
        dsizes.put(sizes);
        doffs.put(offsets);
        const int nt = static_cast<int>(sizes.size());
        if (bf16) {
            sr::update_bf16_multi_tensor(reinterpret_cast<nv_bfloat16**>(dp.ptr),
                                         reinterpret_cast<nv_bfloat16**>(dg.ptr),
                                         dsizes.ptr,
                                         nt,
                                         st.s1.ptr,
                                         st.s2.ptr,
                                         st.c1.ptr,
                                         st.c2.ptr,
                                         doffs.ptr,
                                         total,
                                         kLr,
                                         kB1,
                                         kB2,
                                         step,
                                         kEps,
                                         kWd,
                                         nullptr,
                                         nullptr,
                                         nullptr,
                                         nullptr,
                                         k);
        } else {
            optimizers::flash_adamw_update_8bit_multi_tensor(reinterpret_cast<float**>(dp.ptr),
                                                             reinterpret_cast<float**>(dg.ptr),
                                                             dsizes.ptr,
                                                             nt,
                                                             st.s1.ptr,
                                                             st.s2.ptr,
                                                             st.c1.ptr,
                                                             st.c2.ptr,
                                                             doffs.ptr,
                                                             total,
                                                             kLr,
                                                             kB1,
                                                             kB2,
                                                             step,
                                                             kEps,
                                                             kWd,
                                                             nullptr,
                                                             nullptr,
                                                             nullptr,
                                                             nullptr);
        }
        require_cuda(cudaDeviceSynchronize());
        for (size_t t = 0; t < sizes.size(); ++t) {
            if (bf16)
                out16.push_back(p16[t]->get());
            else
                out32.push_back(p32[t]->get());
        }
    };
    std::vector<std::vector<float>> x;
    std::vector<std::vector<nv_bfloat16>> unused, rounded;
    run(false, nullptr, x, unused);
    run(true, &key, x, rounded);
    for (size_t t = 0; t < sizes.size(); ++t) {
        const uint32_t word = sr::step_word(key.seed, sr::tensor_salt(key.salt, static_cast<uint32_t>(t)), step);
        size_t bad = 0;
        for (int i = 0; i < sizes[t]; ++i)
            bad += bits_of(rounded[t][i]) !=
                   sr::bf16_bits_stochastic(x[t][i], sr::noise16(word, static_cast<uint64_t>(i)));
        INFO("tensor " << t);
        REQUIRE(bad == 0);
    }
}
