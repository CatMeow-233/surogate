// Split embedding update: the row gather (fork ledger T137).
// Built into integration-tests by fork/native/cmake/fork_native.cmake; needs a CUDA GPU, skipped otherwise. The CPU
// side (the split itself against upstream's loop, the pipeline's on-demand and deferred jobs) is
// fork/patches/tests/native/test_cpu_step_overlap.py. Here gather_rows runs on a mapped pinned master while a split
// is pending in a real UpdatePipeline, with token ids that repeat and fall outside the table, and the test requires:
//   - the rows the ids name equal, bit for bit, upstream's convert_to_work of the whole master (convert_dtype for
//     FP32 -> BF16, a copy for BF16 -> BF16) taken after the whole update;
//   - every other row of the work buffer keeps its earlier bytes (the copy touches only those rows);
//   - the rows job ran before the copy and the rest job did not have to (the call waits for the rows only);
//   - without forward ids, or with no job pending for the master, gather_rows returns false and copies nothing.
#include <catch2/catch_test_macros.hpp>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <vector>

#include "kernels/kernels.h"
#include "surogate_fork/cpu_embed_split.h"
#include "surogate_fork/cpu_step_pipeline.h"
#include "utilities/tensor.h"

namespace {

namespace es = surogate_fork::cpu_embed_split;
namespace pl = surogate_fork::cpu_step_pipeline;

bool have_gpu() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

void require_cuda(cudaError_t status) {
    REQUIRE(status == cudaSuccess);
}

std::uint16_t bf16_bits(float f) {
    const __nv_bfloat16 b = __float2bfloat16(f);
    std::uint16_t u;
    std::memcpy(&u, &b, 2);
    return u;
}

void run_case(ETensorDType master_dtype) {
    constexpr long kRows = 1000;
    constexpr long kWidth = 96;
    const std::size_t elem = master_dtype == ETensorDType::FP32 ? 4 : 2;
    void* host = nullptr;
    require_cuda(cudaHostAlloc(&host, kRows * kWidth * elem, cudaHostAllocMapped));
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (long i = 0; i < kRows * kWidth; ++i) {
        const float v = dist(rng);
        if (master_dtype == ETensorDType::FP32) {
            static_cast<float*>(host)[i] = v;
        } else {
            const std::uint16_t u = bf16_bits(v);
            std::memcpy(static_cast<std::byte*>(host) + 2 * i, &u, 2);
        }
    }
    const std::vector<long> shape{kRows, kWidth};
    Tensor master = Tensor::from_pointer(static_cast<std::byte*>(host), -1, master_dtype, shape);
    void* dwork = nullptr;
    require_cuda(cudaMalloc(&dwork, kRows * kWidth * 2));
    require_cuda(cudaMemset(dwork, 0x5a, kRows * kWidth * 2));
    Tensor work = Tensor::from_pointer(static_cast<std::byte*>(dwork), 0, ETensorDType::BF16, shape);

    std::vector<std::int32_t> ids = {5, 17, 17, 999, -1, 1000, 4096, 0, 5, 300};
    std::int32_t* dids = nullptr;
    require_cuda(cudaMalloc(&dids, ids.size() * sizeof(std::int32_t)));
    require_cuda(cudaMemcpy(dids, ids.data(), ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
    cudaStream_t stream = nullptr;
    cudaEvent_t done = nullptr;
    require_cuda(cudaStreamCreate(&stream));
    require_cuda(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    require_cuda(cudaEventRecord(done, stream));

    // Nothing pending: upstream's path (and the master is declared from now on).
    const es::ForwardIdsView view{ids.data(), dids, ids.size()};
    es::set_forward_ids(&view);
    REQUIRE_FALSE(es::gather_rows(master, work, done, stream));
    REQUIRE(es::declared(master.Data));

    // A split whose "update" adds 0.5 to every element of its range, rows first, the rest held back by a gate.
    std::atomic<bool> gate{false};
    std::atomic<bool> rest_ran{false};
    auto step = [&](std::size_t first, std::size_t n) {
        for (std::size_t i = first; i < first + n; ++i) {
            if (master_dtype == ETensorDType::FP32) {
                static_cast<float*>(host)[i] += 0.5f;
            } else {
                auto* p = static_cast<__nv_bfloat16*>(host) + i;
                *p = __float2bfloat16(__bfloat162float(*p) + 0.5f);
            }
        }
    };
    auto split = std::make_shared<es::Split>(master.Data, kRows, kWidth, step);
    std::vector<pl::Job> jobs = es::make_jobs(split, 0);
    auto rest = std::move(jobs[1].run);
    jobs[1].run = [&, rest] {
        while (!gate.load())
            std::this_thread::yield();
        rest();
        rest_ran.store(true);
    };
    pl::UpdatePipeline pipeline(nullptr);
    pipeline.start(std::move(jobs));

    es::set_forward_ids(nullptr);
    REQUIRE_FALSE(es::gather_rows(master, work, done, stream));  // no forward ids
    es::set_forward_ids(&view);
    REQUIRE(es::gather_rows(master, work, done, stream));
    REQUIRE_FALSE(rest_ran.load());
    require_cuda(cudaStreamSynchronize(stream));
    std::vector<std::uint16_t> got(kRows * kWidth);
    require_cuda(cudaMemcpy(got.data(), dwork, got.size() * 2, cudaMemcpyDeviceToHost));

    gate.store(true);
    pipeline.drain();
    REQUIRE(rest_ran.load());
    es::set_forward_ids(nullptr);

    // Upstream's conversion of the whole (now fully updated) master.
    void* dref = nullptr;
    require_cuda(cudaMalloc(&dref, kRows * kWidth * 2));
    if (master_dtype == ETensorDType::FP32) {
        convert_dtype(reinterpret_cast<nv_bfloat16*>(dref), static_cast<const float*>(host), kRows * kWidth, stream);
    } else {
        require_cuda(cudaMemcpyAsync(dref, host, kRows * kWidth * 2, cudaMemcpyDefault, stream));
    }
    require_cuda(cudaStreamSynchronize(stream));
    std::vector<std::uint16_t> want(kRows * kWidth);
    require_cuda(cudaMemcpy(want.data(), dref, want.size() * 2, cudaMemcpyDeviceToHost));

    std::vector<bool> named(kRows, false);
    for (std::int32_t id : ids)
        if (id >= 0 && id < kRows) named[static_cast<std::size_t>(id)] = true;
    for (long r = 0; r < kRows; ++r) {
        for (long j = 0; j < kWidth; ++j) {
            const std::size_t i = static_cast<std::size_t>(r * kWidth + j);
            if (named[static_cast<std::size_t>(r)]) {
                REQUIRE(got[i] == want[i]);
            } else {
                REQUIRE(got[i] == 0x5a5a);
            }
        }
    }
    cudaFree(dref);
    cudaFree(dids);
    cudaFree(dwork);
    cudaEventDestroy(done);
    cudaStreamDestroy(stream);
    cudaFreeHost(host);
}

}  // namespace

TEST_CASE("T137 split embedding: the row gather copies the named rows as convert_to_work", "[embed-split][cuda]") {
    if (!have_gpu()) SKIP("no CUDA device");
    setenv(es::kEnv, "1", 1);
    if (!es::enabled()) SKIP("SUROGATE_FORK_CPU_EMBED_SPLIT was read as off earlier in this process");
    run_case(ETensorDType::BF16);
    run_case(ETensorDType::FP32);
}
