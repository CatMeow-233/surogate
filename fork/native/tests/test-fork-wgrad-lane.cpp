// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// The wgrad lane (fork ledger T147) on a GPU: the BF16 and FP8-hybrid matmul backward with a lane give the same bits
// as without one, eagerly and replayed from a CUDA graph captured on the main stream, and with accumulation into dW.
// Built into integration-tests by fork/native/cmake/fork_native.cmake. Not run on an RTX 5090 yet.
#include <catch2/catch_test_macros.hpp>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "kernels/kernels.h"
#include "recipes/bf16/bf16_recipe.h"
#include "recipes/fp8_hybrid/fp8_hybrid_recipe.h"
#include "runtime/core/fp8_scaling_state.h"
#include "runtime/training/model.h"
#include "surogate_fork/wgrad_lane_runtime.h"
#include "utilities/allocator.h"

TEST_CASE("The wgrad lane keeps the bits of the matmul backward", "[wgrad_lane][recipe][cuda]") {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        SKIP("No CUDA device available");
    }
    REQUIRE(cudaSetDevice(0) == cudaSuccess);
    cudaDeviceProp properties{};
    REQUIRE(cudaGetDeviceProperties(&properties, 0) == cudaSuccess);
    const bool fp8_ok = properties.major > 8 || (properties.major == 8 && properties.minor >= 9);

    // A block shape at 4096 tokens: the partial last waves the lane is for.
    constexpr int M = 4096;
    constexpr int K = 1024;
    constexpr int N = 3072;
    for (const bool fp8 : {false, true}) {
        if (fp8 && !fp8_ok) continue;
        INFO("fp8=" << fp8);
        auto allocator = std::make_shared<TensorAllocator>();
        IRunState rs(nullptr, 1, M, allocator);
        auto allocate = [&](ETensorDType dtype, const char* name, std::vector<long> shape) {
            return allocator->allocate(dtype, name, shape);
        };
        Tensor scratch = allocate(ETensorDType::BYTE, "lane_scratch", {64l << 20});
        rs.Stack = DeviceMemoryStack(scratch.Data, scratch.bytes(), rs.DeviceId);
        Tensor inp = allocate(ETensorDType::BF16, "lane_inp", {M, K});
        Tensor dout = allocate(ETensorDType::BF16, "lane_dout", {M, N});
        Tensor weight = allocate(ETensorDType::BF16, "lane_weight", {N, K});
        Tensor dinp = allocate(ETensorDType::BF16, "lane_dinp", {M, K});
        Tensor dweight = allocate(ETensorDType::BF16, "lane_dweight", {N, K});
        Tensor grad_quant = allocate(ETensorDType::FP8_E5M2, "lane_grad_quant", {M, N});
        grad_quant.Stats = allocate(ETensorDType::FP32, "lane_grad_quant_stats", {Tensor::STATS_FLOATS}).get<float>();

        auto upload = [&](Tensor& t, int salt) {
            std::vector<nv_bfloat16> v(t.nelem());
            for (std::size_t i = 0; i < v.size(); ++i)
                v[i] = static_cast<float>(static_cast<int>((i * 2654435761u + salt) % 255) - 127) / 64.0f;
            REQUIRE(cudaMemcpy(t.Data, v.data(), t.bytes(), cudaMemcpyHostToDevice) == cudaSuccess);
        };
        upload(inp, 1);
        upload(dout, 2);
        upload(weight, 3);
        auto read = [&](const Tensor& t) {
            REQUIRE(cudaStreamSynchronize(rs.MainStream) == cudaSuccess);
            std::vector<std::uint16_t> v(t.nelem());
            REQUIRE(cudaMemcpy(v.data(), t.Data, t.bytes(), cudaMemcpyDeviceToHost) == cudaSuccess);
            return v;
        };

        modules::MatmulContext ctx;
        ctx.inp = &inp;
        ctx.weight = &weight;
        ctx.dout = &dout;
        ctx.dinp = &dinp;
        ctx.dweight = &dweight;
        ctx.dout_quant = &grad_quant;
        ctx.B = 1;
        ctx.T = M;
        ctx.C_in = K;
        ctx.C_out = N;
        ctx.run_state = &rs;
        ctx.stream = rs.MainStream;
        ctx.allow_fp8 = fp8;
        ctx.op_caps = dsl::OpCapabilities{dsl::OpCapabilityFp8Eligible};
        ctx.matmul_caps = dsl::MatmulCapabilities{dsl::MatmulCapabilityFp8BackwardEligible};
        recipes::BF16Recipe bf16_recipe;
        recipes::FP8HybridRecipe fp8_recipe;
        const recipes::Recipe& recipe = fp8 ? static_cast<const recipes::Recipe&>(fp8_recipe) : bf16_recipe;

        // Two micro-steps: the second accumulates into dW.
        auto step_pair = [&](bool graph) {
            REQUIRE(cudaMemsetAsync(dweight.Data, 0, dweight.bytes(), rs.MainStream) == cudaSuccess);
            auto body = [&] {
                ctx.accumulate = false;
                recipe.backward_matmul(ctx);
                ctx.accumulate = true;
                recipe.backward_matmul(ctx);
            };
            if (!graph) {
                body();
            } else {
                cudaGraph_t g = nullptr;
                cudaGraphExec_t exec = nullptr;
                REQUIRE(cudaStreamBeginCapture(rs.MainStream, cudaStreamCaptureModeGlobal) == cudaSuccess);
                body();
                REQUIRE(cudaStreamEndCapture(rs.MainStream, &g) == cudaSuccess);
                REQUIRE(cudaGraphInstantiate(&exec, g, 0) == cudaSuccess);
                REQUIRE(cudaGraphLaunch(exec, rs.MainStream) == cudaSuccess);
                REQUIRE(cudaStreamSynchronize(rs.MainStream) == cudaSuccess);
                REQUIRE(cudaGraphExecDestroy(exec) == cudaSuccess);
                REQUIRE(cudaGraphDestroy(g) == cudaSuccess);
            }
            REQUIRE(rs.Stack.bytes_used() == 0);
            return std::make_pair(read(dinp), read(dweight));
        };

        surogate_fork::wgrad_lane::detach(rs.MainStream);  // serial first, whatever the switch says
        const auto serial = step_pair(false);
        const auto serial_graph = step_pair(true);
        REQUIRE(serial_graph == serial);
        if (!surogate_fork::wgrad_lane::CudaApi::find(rs.MainStream)) {  // the switch may have attached one already
            surogate_fork::wgrad_lane::attach_lane(rs);
        }
        REQUIRE(surogate_fork::wgrad_lane::CudaApi::find(rs.MainStream) != nullptr);
        const auto lane = step_pair(false);
        const auto lane_graph = step_pair(true);
        surogate_fork::wgrad_lane::detach(rs.MainStream);
        REQUIRE(surogate_fork::wgrad_lane::CudaApi::find(rs.MainStream) == nullptr);
        REQUIRE(lane.first == serial.first);
        REQUIRE(lane.second == serial.second);
        REQUIRE(lane_graph.first == serial.first);
        REQUIRE(lane_graph.second == serial.second);
    }
}
