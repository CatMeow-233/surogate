// GPU cases for the fork's bounded top-128 sampler (ledger T127) and split-row untruncated draw (ledger T128).
//
// Both must draw exactly the token upstream's route draws. On the card the reference is upstream's route itself:
//
// 1. Switches unset (ctest sinfer_sampler_bounded_test): ops::sample() is upstream's route. The fork's kernels are
//    launched directly on the same rows (launch_prepare / launch_commit around upstream's sampling_sort_launch and
//    sampling_wide_kernel for the wide rows; split_row::launch_unchecked at 2048, 4096 and 16384 tokens a unit for
//    the untruncated rows), and `out` and every row's token_counts must match bit for bit after 8 calls. Rows:
//    262,144 and 151,936 tokens (physical stride 64 past the domain), 32 columns of Gaussian, Zipf-like, peaked,
//    spiked, grammar-masked, biased and penalised logits, under Gemma's and Llama's defaults, min_p, top_k 21 .. 1000,
//    and untruncated rows with and without min_p. With SUROGATE_SERVE_SAMPLER_FP32=1 (ctest
//    sinfer_sampler_bounded_fp32_test) the reference is T42's route and the fork draws with T42's function.
// 2. Switches set (ctest sinfer_sampler_bounded_on_test: SUROGATE_SERVE_SAMPLER_BOUNDED=1 and
//    SUROGATE_SERVE_SAMPLER_SPLIT_ROW=1): ops::sample() runs the fork's routes through the launcher hooks; the reference
//    is upstream's sort and sampling_wide_kernel launched directly for the wide rows, and the direct split draw (case
//    1's) for the untruncated rows. This checks the hooks and the workspace sizing.
// 3. SUROGATE_FORK_SERVE_SORT_TILE=16 alone (ctest sinfer_sampler_sort_tile_test, ledger T148): case 1, where
//    ops::sample() now books sort keys for 16 columns and sorts the 32 columns in two tiles (sampler_sort_tile.cuh),
//    while the direct route below sorts the rows the bounded route leaves all at once in upstream's layout of 32
//    columns; and ops::sample() against upstream's sort and sampling_wide_kernel launched directly over all 32
//    columns for every wide row (the bounded route not involved). Equal outputs and token_counts mean the tiled sort
//    draws upstream's tokens on the card.
//
// It also prints how many wide rows the bounded route served. fork/native/cmake/fork_native.cmake builds it as
// sinfer_sampler_bounded_test beside sinfer_speculative_round_test. Exit 77 without a CUDA device.

#include "api/ops/sampling.h"
#include "ops/common/sampling_workspace.h"
#include "ops/op_tester.h"
#include "surogate_fork/sampler_bounded.cuh"
#include "surogate_fork/sampler_split_row.cuh"
#include "surogate_fork/sampler_sort_tile.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace sinfer;
using namespace sinfer::test;
namespace sb = surogate_fork::bounded;
namespace sr = surogate_fork::split_row;

namespace {

constexpr int kPurpose = ops::kSamplePurposeDecode;
constexpr int kBatch = 32;
constexpr int kCalls = 8;

struct Rows {
    int domain = 0, physical = 0;
    std::vector<float> logits;                  // [kBatch][physical]
    std::vector<ops::SamplingConfig> configs;  // device pointers filled in by Device
    std::vector<int> bias_rows, count_rows, mask_rows;
};

// Column c's logits and its config; `wide` picks the filtered-wide configs (T127) or the untruncated ones (T128).
Rows make_rows(int domain, bool wide, std::uint32_t seed) {
    Rows r;
    r.domain = domain;
    r.physical = domain + 64;
    r.logits.assign(static_cast<std::size_t>(r.physical) * kBatch, -1.0e4f);
    std::mt19937 rng(seed);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    for (int c = 0; c < kBatch; ++c) {
        float* x = r.logits.data() + static_cast<std::size_t>(c) * r.physical;
        const int kind = c % 8;
        for (int v = 0; v < domain; ++v) {
            float value = 2.0f * gauss(rng);
            if (kind == 1) value = 12.0f - 1.1f * std::log(1.0f + static_cast<float>((v * 7919) % domain));
            if (kind == 2 && v % 50000 == 3) value = 16.0f;
            if (kind == 3) value = 0.25f * gauss(rng);
            x[v] = value;
        }
        if (kind == 3) {  // 128 spikes, one a group
            for (int i = 0; i < 128; ++i) x[(i * (domain / 128)) + (i % 32)] = 4.0f + 0.03125f * static_cast<float>(i);
        }
        if (kind == 7) {
            for (int v = 0; v < domain; v += 97) x[v] = -INFINITY;
        }
        ops::SamplingConfig cfg;
        cfg.seed = 0xC0FFEEull + static_cast<unsigned>(c);
        if (wide) {
            const int which = c % 9;
            const float temperature[] = {1.0f, 0.6f, 0.8f, 0.7f, 1.3f, 1.0f, 1.0f, 0.9f, 1.0f};
            const int top_k[] = {64, 0, 0, 21, 128, 1000, 200, 100, 300};
            const float top_p[] = {0.95f, 0.9f, 0.95f, 1.0f, 0.8f, 0.9f, 0.9f, 0.5f, 1.0f};
            const float min_p[] = {0.0f, 0.0f, 0.05f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            cfg.temperature = temperature[which];
            cfg.top_k = top_k[which];
            cfg.top_p = top_p[which];
            cfg.min_p = min_p[which];
        } else {
            cfg.temperature = c % 3 == 0 ? 1.0f : c % 3 == 1 ? 0.7f : 1.4f;
            cfg.top_k = c % 2 == 0 ? 0 : -1;
            cfg.min_p = c % 4 == 1 ? 0.05f : 0.0f;
        }
        r.configs.push_back(cfg);
        if (kind == 4) r.bias_rows.push_back(c);
        if (kind == 5) r.count_rows.push_back(c);
        if (kind == 6) r.mask_rows.push_back(c);
    }
    round_to_bf16(r.logits);
    return r;
}

struct Device {
    DeviceBuffer logits, configs, positions, out, counts, bias, mask;
    std::vector<ops::SamplingConfig> host_configs;
    std::vector<int> host_counts;
    int domain = 0, physical = 0;

    explicit Device(const Rows& r) : domain(r.domain), physical(r.physical) {
        logits = to_device_bf16(r.logits);
        std::vector<int> positions(static_cast<std::size_t>(kBatch) * kCalls);
        for (std::size_t i = 0; i < positions.size(); ++i) positions[i] = 50 + static_cast<int>(i);
        this->positions = to_device(positions);
        out = DeviceBuffer(positions.size() * sizeof(std::int32_t));
        host_counts.assign(static_cast<std::size_t>(domain) * kBatch, 0);
        std::mt19937 rng(5);
        for (std::size_t i = 0; i < host_counts.size(); i += 61) host_counts[i] = 1 + static_cast<int>(rng() % 3);
        counts = to_device(host_counts);
        std::vector<float> bias(static_cast<std::size_t>(domain), 0.0f);
        for (int v = 0; v < domain; v += 13) bias[static_cast<std::size_t>(v)] = 0.37f * static_cast<float>(v % 7) - 1.0f;
        this->bias = to_device(bias);
        std::vector<std::int32_t> mask(static_cast<std::size_t>((domain + 31) / 32), 0);
        for (int v = 0; v < domain; v += 1499) mask[static_cast<std::size_t>(v / 32)] |= 1 << (v % 32);
        this->mask = to_device(mask);
        host_configs = r.configs;
        for (int c : r.bias_rows) host_configs[c].logit_bias = static_cast<const float*>(this->bias.p);
        for (int c : r.mask_rows) host_configs[c].token_bitmask = static_cast<const std::int32_t*>(this->mask.p);
        for (int c : r.count_rows) {
            host_configs[c].token_counts = static_cast<std::int32_t*>(counts.p) + static_cast<std::size_t>(c) * domain;
            host_configs[c].presence_penalty = 0.4f;
            host_configs[c].frequency_penalty = 0.2f;
            host_configs[c].repetition_penalty = 1.1f;
        }
        configs = to_device(host_configs);
    }
    void reset_counts() { counts.copy_from_host(host_counts.data(), host_counts.size() * sizeof(int)); }
    Tensor logits_tensor() const { return Tensor(logits.p, DType::BF16, {physical, kBatch}); }
    Tensor out_tensor(int call) const {
        return Tensor(static_cast<std::int32_t*>(out.p) + call * kBatch, DType::I32, {kBatch});
    }
    Tensor positions_tensor(int call) const {
        return Tensor(static_cast<std::int32_t*>(positions.p) + call * kBatch, DType::I32, {kBatch});
    }
    const std::int32_t* positions_at(int call) const { return static_cast<const std::int32_t*>(positions.p) + call * kBatch; }
    const ops::SamplingConfig* config_ptr() const { return static_cast<const ops::SamplingConfig*>(configs.p); }
};

struct Result {
    std::vector<int> tokens, counts;
};

Result collect(Device& d) {
    cuda_synchronize();
    return {from_device<int>(d.out, static_cast<std::size_t>(kBatch) * kCalls),
            from_device<int>(d.counts, d.host_counts.size())};
}

// ops::sample(): upstream's route with the switches unset, the fork's with them set.
Result public_sample(Device& d) {
    d.reset_counts();
    const std::size_t bytes = ops::sampling_workspace_capacity_bytes(d.domain, kBatch, kBatch);
    WorkspaceArena workspace(std::max<std::size_t>(256, bytes));
    for (int call = 0; call < kCalls; ++call) {
        Tensor out = d.out_tensor(call);
        ops::sample(d.logits_tensor(), out, d.domain, d.config_ptr(), d.positions_tensor(call), kPurpose, workspace,
                    nullptr);
    }
    return collect(d);
}

// The wide rows: upstream's sort and sampling_wide_kernel, with or without the fork's bounded route around them.
Result wide_route(Device& d, bool bounded, bool fp32, long* served) {
    d.reset_counts();
    const auto layout = ops::make_sampling_workspace_layout(d.domain, kBatch);
    const sb::Layout fork = sb::layout(d.domain, kBatch, sizeof(ops::SamplingConfig));
    DeviceBuffer buffer(layout.bytes + fork.bytes);
    const DeviceSpan span{buffer.p, buffer.bytes};
    const ops::SamplingWorkspace scratch = layout.bind(span);
    const auto* logits = static_cast<const __nv_bfloat16*>(d.logits.p);
    for (int call = 0; call < kCalls; ++call) {
        auto* out = static_cast<std::int32_t*>(d.out.p) + call * kBatch;
        const ops::SamplingConfig* configs = d.config_ptr();
        if (bounded) {
            configs = sb::launch_prepare(logits, d.physical, d.domain, d.config_ptr(), d.positions_at(call), kPurpose,
                                         kBatch, span, layout.bytes, fp32, nullptr);
        }
        const auto* sorted = ops::sampling_sort_launch(d.logits_tensor(), d.domain, configs, nullptr, nullptr, 1,
                                                       kBatch, scratch, static_cast<std::size_t>(d.domain) * 8, nullptr);
        const auto kernel = fp32 ? &surogate_fork::sampler::sampling_wide_fp32_kernel : &ops::sampling_wide_kernel;
        kernel<<<kBatch, ops::kSamplerBlock>>>(logits, sorted, out, configs, d.positions_at(call), kPurpose, d.domain,
                                               d.physical);
        cuda_check_last_launch("sampling_wide_kernel");
        if (bounded) {
            sb::launch_commit(out, d.domain, d.config_ptr(), kBatch, span, layout.bytes, nullptr);
            cuda_synchronize();
            const auto rows = from_device<sb::RowState>(static_cast<const std::byte*>(buffer.p) + layout.bytes + fork.rows,
                                                        kBatch);
            for (const auto& row : rows) *served += row.certified;
        }
    }
    return collect(d);
}

Result split_draw(Device& d, int chunk) {
    d.reset_counts();
    const sr::Layout l = sr::layout(d.domain, kBatch);
    DeviceBuffer buffer(l.bytes);
    for (int call = 0; call < kCalls; ++call) {
        sr::launch_unchecked(static_cast<const __nv_bfloat16*>(d.logits.p), static_cast<std::int32_t*>(d.out.p) + call * kBatch,
                             d.config_ptr(), d.positions_at(call), kPurpose, d.domain, d.physical, kBatch,
                             DeviceSpan{buffer.p, buffer.bytes}, 0, chunk, nullptr);
    }
    return collect(d);
}

int compare(const char* what, const Result& a, const Result& b) {
    int tokens = 0, counts = 0;
    for (std::size_t i = 0; i < a.tokens.size(); ++i) tokens += a.tokens[i] != b.tokens[i];
    for (std::size_t i = 0; i < a.counts.size(); ++i) counts += a.counts[i] != b.counts[i];
    std::cout << what << ": " << a.tokens.size() << " draws, " << tokens << " tokens and " << counts
              << " token_counts entries differ\n";
    return tokens + counts != 0;
}

}  // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    const bool on = sb::enabled() && sr::enabled();
    const bool off = !sb::enabled() && !sr::enabled();
    if (!on && !off) {
        std::cerr << "set both SUROGATE_SERVE_SAMPLER_BOUNDED and SUROGATE_SERVE_SAMPLER_SPLIT_ROW to 1, or neither\n";
        return 1;
    }
    const bool fp32 = surogate_fork::sampler::sampler_fp32_enabled();
    int failures = 0;
    for (int domain : {262144, 151936}) {
        Rows wide = make_rows(domain, true, 11 + static_cast<unsigned>(domain));
        Device dw(wide);
        long served = 0;
        if (off) {
            const Result reference = public_sample(dw);
            failures += compare(("T127 " + std::to_string(domain) + " bounded route against sample()").c_str(),
                                wide_route(dw, true, fp32, &served), reference);
            if (surogate_fork::sort_tile::tile() > 0) {  // ledger T148
                long unused = 0;
                failures += compare(("T148 " + std::to_string(domain) + " sample() in tiles of " +
                                     std::to_string(surogate_fork::sort_tile::tile()) + " against the untiled sort")
                                        .c_str(),
                                    reference, wide_route(dw, false, fp32, &unused));
            }
        } else {
            const Result reference = wide_route(dw, false, fp32, &served);
            failures += compare(("T127 " + std::to_string(domain) + " sample() through the hook against the sort").c_str(),
                                public_sample(dw), reference);
            wide_route(dw, true, fp32, &served);
        }
        std::cout << "T127 " << domain << ": the bounded route served " << served << " of " << kBatch * kCalls
                  << " wide draws\n";
        Rows untruncated = make_rows(domain, false, 23 + static_cast<unsigned>(domain));
        Device du(untruncated);
        if (off) {
            const Result reference = public_sample(du);
            for (int chunk : {2048, 4096, 16384}) {
                failures += compare(("T128 " + std::to_string(domain) + " split draw, chunk " + std::to_string(chunk) +
                                     ", against sample()").c_str(),
                                    split_draw(du, chunk), reference);
            }
        } else {
            const Result reference = split_draw(du, 2048);
            failures += compare(("T128 " + std::to_string(domain) + " sample() through the hook against the split draw")
                                    .c_str(),
                                public_sample(du), reference);
        }
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " T127/T128 cases (switches " << (on ? "on" : "off")
              << ", T42 " << (fp32 ? "on" : "off") << ")\n";
    return failures == 0 ? 0 : 1;
}
