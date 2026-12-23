// LM-head row compaction under CUDA graphs (fork ledger T109): the device side.
// Built into integration-tests by fork/native/cmake/fork_native.cmake; needs a CUDA GPU, skipped otherwise. The CPU
// side is fork/patches/tests/native/test_lmhead_passes.py (the same kernels compiled as host C++, with the model of
// the fused LM head). Here the production launchers run on the device:
//   - upstream's compact_valid_indices followed by surogate_fork::lmhead::pad_compact_indices: the first n slots are
//     the valid rows in order, slots [n, rows) the first ignored row, the overflow flag stays 0; rows < n sets it and
//     writes nothing; rows == n changes nothing;
//   - the same sequence captured in a CUDA graph and replayed on other targets (the count read on the device only);
//   - zero_pad_rows_bf16: rows [n, rows) become zero, every other element keeps its bits (C a multiple of 8 and not).
#include <catch2/catch_test_macros.hpp>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include "kernels/kernels.h"
#include "surogate_fork/lmhead_passes.h"

namespace {

namespace lh = surogate_fork::lmhead;

bool have_gpu() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

template <typename T>
struct Buffer {
    T* ptr = nullptr;
    std::size_t count = 0;
    explicit Buffer(std::size_t n) : count(n) { REQUIRE(cudaMalloc(&ptr, (n ? n : 1) * sizeof(T)) == cudaSuccess); }
    ~Buffer() { cudaFree(ptr); }
    void put(const std::vector<T>& v) {
        REQUIRE(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess);
    }
    std::vector<T> get() const {
        std::vector<T> out(count);
        REQUIRE(cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess);
        return out;
    }
};

std::vector<int> make_targets(int rows, int salt) {
    std::vector<int> t(rows);
    for (int i = 0; i < rows; ++i) t[i] = ((i * 7 + salt) % 5 == 0 || i < 3 + salt % 4) ? -100 : (i * 31 + salt) % 1000;
    return t;
}

void expect_padded(const std::vector<int>& targets, const std::vector<int>& idx, int rows) {
    std::vector<int> valid;
    int first_ignored = -1;
    for (int i = 0; i < static_cast<int>(targets.size()); ++i) {
        if (targets[i] != -100) valid.push_back(i);
        else if (first_ignored < 0) first_ignored = i;
    }
    for (int i = 0; i < rows; ++i)
        REQUIRE(idx[i] == lh::padded_slot(i, static_cast<int>(valid.size()), valid.data(), first_ignored));
}

}  // namespace

TEST_CASE("fork T109: pad_compact_indices after the ordered compaction", "[lmhead-passes]") {
    if (!have_gpu()) SKIP("no CUDA device");
    for (int all : {37, 1024, 4096, 5000}) {
        const auto targets = make_targets(all, all);
        int n = 0;
        for (int t : targets) n += t != -100;
        for (int rows : {n, n + 1, (n + 255) / 256 * 256 > all ? all : (n + 255) / 256 * 256, all, n - 1}) {
            if (rows < 1) continue;
            Buffer<int> tg(all), idx(all), nv(1), ov(1);
            tg.put(targets);
            REQUIRE(cudaMemset(ov.ptr, 0, sizeof(int)) == cudaSuccess);
            REQUIRE(cudaMemset(idx.ptr, 0x7f, all * sizeof(int)) == cudaSuccess);
            compact_valid_indices(tg.ptr, idx.ptr, nv.ptr, all, nullptr);
            const auto before = idx.get();
            lh::pad_compact_indices(idx.ptr, nv.ptr, tg.ptr, all, rows, ov.ptr, nullptr);
            REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
            const auto after = idx.get();
            const int overflow = ov.get()[0];
            if (rows < n) {
                REQUIRE(overflow == 1);
                REQUIRE(after == before);
            } else {
                REQUIRE(overflow == 0);
                expect_padded(targets, after, rows);
                for (int i = rows; i < all; ++i) REQUIRE(after[i] == before[i]);
            }
        }
    }
}

TEST_CASE("fork T109: the padded compaction replays from a graph on new targets", "[lmhead-passes]") {
    if (!have_gpu()) SKIP("no CUDA device");
    const int all = 4096, rows = 3328;
    Buffer<int> tg(all), idx(all), nv(1), ov(1);
    REQUIRE(cudaMemset(ov.ptr, 0, sizeof(int)) == cudaSuccess);
    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);
    tg.put(make_targets(all, 1));
    cudaGraph_t graph = nullptr;
    REQUIRE(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
    compact_valid_indices(tg.ptr, idx.ptr, nv.ptr, all, stream);
    lh::pad_compact_indices(idx.ptr, nv.ptr, tg.ptr, all, rows, ov.ptr, stream);
    REQUIRE(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    REQUIRE(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess);
    for (int salt : {1, 2, 3, 9}) {
        const auto targets = make_targets(all, salt);
        int n = 0;
        for (int t : targets) n += t != -100;
        REQUIRE(n <= rows);
        tg.put(targets);
        REQUIRE(cudaGraphLaunch(exec, stream) == cudaSuccess);
        REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
        REQUIRE(nv.get()[0] == n);
        expect_padded(targets, idx.get(), rows);
        REQUIRE(ov.get()[0] == 0);
    }
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
}

TEST_CASE("fork T109: zero_pad_rows_bf16 zeroes the padded rows only", "[lmhead-passes]") {
    if (!have_gpu()) SKIP("no CUDA device");
    for (int C : {1024, 4096, 1000, 13})
        for (int n : {0, 100, 511, 512}) {
            const int rows = 512;
            std::vector<__nv_bfloat16> host(static_cast<std::size_t>(rows) * C + 64, __float2bfloat16(1.5f));
            Buffer<__nv_bfloat16> buf(host.size());
            Buffer<int> nv(1);
            buf.put(host);
            nv.put({n});
            lh::zero_pad_rows_bf16(buf.ptr, nv.ptr, rows, C, nullptr);
            REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
            const auto out = buf.get();
            for (std::size_t i = 0; i < out.size(); ++i) {
                const bool zero = i >= static_cast<std::size_t>(n) * C && i < static_cast<std::size_t>(rows) * C;
                std::uint16_t bits;
                std::memcpy(&bits, &out[i], 2);
                REQUIRE(bits == (zero ? 0u : 0x3FC0u));
            }
        }
}
