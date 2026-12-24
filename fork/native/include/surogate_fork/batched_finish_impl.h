// Fork-owned (ledger T125). ProgramImplCore::finish_staged_prompts: the zero-suffix step of
// several staged prompts at once (surogate_fork/batched_finish.h says what and why). Included at
// the end of family/impl/runtime/program_impl.h, inside nothing: it opens the family namespace
// itself, as the other *_impl.h files do.
//
// The device half replaces, for n lanes, what sample_from_hidden does for one (text_prefill_impl.h):
// logits_from_hidden over the gathered [hidden, n] tail hiddens, apply the softcap (inside it),
// sample with the lanes' configs, sampled_logprob, then one copy of the tokens and log-
// probabilities to the host and one device synchronisation. The host half is advance_prefill's
// tail after its sync, twinned below; test_batched_finish.py pins the upstream statements the
// twin copies.
#pragma once

#include "surogate_fork/batched_finish.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS {

bool ProgramImplCore::batched_finish_eligible(std::uint32_t lane) const noexcept {
    if (lane >= max_concurrency) { return false; }
    const RequestControl& request = requests[lane];
    const SequenceState& sequence = sequences[lane];
    if (request.lifecycle != Lifecycle::Prefilling || !request.prefill) { return false; }
    const bool plain_backend = speculative_backend == SpeculativeBackend::None && !pipeline_stage() &&
                               stage_holds_head() && io.ordinary.has_value();
    const surogate_fork::batched_finish::Candidate c = surogate_fork::batched_finish::candidate_of(
        request, sequence, plain_backend, ops::lora_enabled(), MtpBridgeMode::None);
    return surogate_fork::batched_finish::eligible(c);
}

std::size_t ProgramImplCore::finish_staged_prompts(std::span<const std::uint32_t> lanes,
                                                   std::vector<std::uint32_t>& finished,
                                                   std::vector<runtime::PrefillStepResult>& results) {
    finished.clear();
    results.clear();
    if (!surogate_fork::batched_finish::enabled() || !io.ordinary.has_value()) { return 0; }
    const auto capacity = static_cast<std::size_t>(io.ordinary->hidden.ne[1]);
    surogate_fork::batched_finish::select_lanes(
        lanes, capacity, [&](std::uint32_t lane) { return batched_finish_eligible(lane); }, finished);
    if (finished.empty()) { return 0; }  // fewer than two: a lone prompt keeps upstream's step
    const auto n            = static_cast<std::int32_t>(finished.size());
    const auto started      = Clock::now();
    constexpr std::size_t kConfig = sizeof(ops::SamplingConfig);
    static_assert(kConfig % sizeof(std::int32_t) == 0, "sampling configs are whole I32 words");
    if (sampling_config.ne[0] * static_cast<std::int64_t>(sizeof(std::int32_t)) !=
        static_cast<std::int64_t>(kConfig)) {
        finished.clear();  // the per-lane config column is not one SamplingConfig: keep upstream
        return 0;
    }
    // Rows: gathered configs, positions, tokens and log-probabilities. Its own small buffer,
    // outside the workspace the ordinary round's plan sized (row_layout, test_batched_finish.py).
    static_assert(sizeof(TokenId) == sizeof(std::int32_t), "sampled tokens are I32 rows");
    const surogate_fork::batched_finish::RowLayout layout = surogate_fork::batched_finish::row_layout(capacity, kConfig);
    if (surogate_fork::batched_finish::rows_need_allocation(static_cast<bool>(batched_finish_rows),
                                                           batched_finish_row_capacity, capacity)) {
        void* memory = nullptr;
        if (cudaMalloc(&memory, layout.bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            finished.clear();
            return 0;
        }
        batched_finish_rows = std::shared_ptr<void>(memory, [](void* p) { (void)cudaFree(p); });
        batched_finish_row_capacity = capacity;
    }
    auto* base = static_cast<std::byte*>(batched_finish_rows.get());
    auto* configs = reinterpret_cast<ops::SamplingConfig*>(base + layout.configs);
    auto* positions_ptr = reinterpret_cast<std::int32_t*>(base + layout.positions);
    auto* tokens_ptr = reinterpret_cast<std::int32_t*>(base + layout.tokens);
    auto* logprob_ptr = reinterpret_cast<float*>(base + layout.logprobs);
    Tensor positions(positions_ptr, DType::I32, {n});
    Tensor tokens(tokens_ptr, DType::I32, {n});
    Tensor logprobs(logprob_ptr, DType::FP32, {n});

    batched_finish_host_tokens.resize(finished.size());
    batched_finish_host_logprobs.resize(finished.size());
    mark_workspace_usage(workspace_plan.ordinary_round);
    try {
        Tensor hidden = io.ordinary->hidden.slice(1, 0, n);
        Tensor logits = io.ordinary->logits.slice(1, 0, n);
        // Row r: lane finished[r]'s tail hidden into column r, its config into configs[r], position
        // its prompt length (surogate_fork/batched_finish.h, plan_rows; test_batched_finish.py).
        surogate_fork::batched_finish::plan_rows(
            finished,
            [&](std::uint32_t lane) {
                const SequenceState& sequence = sequences[lane];
                return surogate_fork::batched_finish::LaneRow{.tail_hidden   = sequence.tail_hidden.data,
                                                              .tail_bytes    = sequence.tail_hidden.bytes(),
                                                              .prompt_tokens = requests[lane].prefill->prompt_tokens};
            },
            hidden.data, static_cast<std::size_t>(hidden.nb[1]), hidden.slice(1, 0, 1).bytes(), sampling_config.data,
            static_cast<std::size_t>(sampling_config.nb[1]), configs, kConfig, batched_finish_copies,
            batched_finish_host_positions);
        for (const surogate_fork::batched_finish::Copy& copy : batched_finish_copies) {
            CUDA_CHECK(cudaMemcpyAsync(copy.dst, copy.src, copy.bytes, cudaMemcpyDeviceToDevice, device.stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(positions_ptr, batched_finish_host_positions.data(),
                                   finished.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, device.stream));
        work.reset();
        schedule::TextContext card(device, model, work, {}, decoder->linear_attention, io, prefill_hidden,
                                   prefill_chunk, 0);
        card.set_stage(stage);
        card.logits_from_hidden(hidden, logits);
        ops::sample(logits, tokens, model.geometry.token_domain, configs, positions, ops::kSamplePurposePrefill,
                    work, device.stream);
        ops::sampled_logprob(logits, tokens, logprobs, model.geometry.token_domain, configs, device.stream);
        // The single-lane scalars the one-prompt step leaves behind, as its last prompt leaves them.
        const std::uint32_t last = finished.back();
        CUDA_CHECK(cudaMemcpyAsync(io.pos.data, &batched_finish_host_positions.back(), sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));
        set_device_i32(io.rope_pos, checked_i32(requests[last].prefill->prompt_tokens, "rope position") +
                                        sequences[last].rope_delta);
        CUDA_CHECK(cudaMemcpyAsync(batched_finish_host_tokens.data(), tokens_ptr, finished.size() * sizeof(TokenId),
                                   cudaMemcpyDeviceToHost, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(batched_finish_host_logprobs.data(), logprob_ptr, finished.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, device.stream));
        device.synchronize();
        work.reset();
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        work.reset();
        for (const std::uint32_t lane : finished) { clear_lane(sequences[lane], requests[lane]); }
        throw;
    }
    validate_licensed_tokens(std::span<const TokenId>(batched_finish_host_tokens));
    const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
    results.reserve(finished.size());
    surogate_fork::batched_finish::for_each_result(
        std::span<const std::uint32_t>(finished), std::span<const TokenId>(batched_finish_host_tokens),
        std::span<const float>(batched_finish_host_logprobs),
        [&](std::size_t, std::uint32_t lane, std::span<const TokenId> token, std::span<const float> logprob) {
            SequenceState& sequence = sequences[lane];
            RequestControl& request = requests[lane];
            RequestControl::Prefill& staged = *request.prefill;
            const runtime::BeginSummary summary{.prompt_tokens        = staged.prompt_tokens,
                                                .reused_prompt_tokens = staged.base,
                                                .prefix_reuse_path    = reported_reuse(staged)};
            // Twin of advance_prefill after its device.synchronize() (zero-suffix, no draft head).
            staged.elapsed_seconds += seconds;
            const double vision_seconds = 0.0;  // no image prompt is batched
            const std::optional<RewriteCheckpointSpec> rewrite_checkpoint_capture = staged.rewrite_checkpoint_capture;
            const std::uint32_t prompt_tokens = staged.prompt_tokens;
            if (sequence.ledger.size() != prompt_tokens) {
                throw std::logic_error("candidate token ledger does not match prompt length");
            }
            sequence.ledger.push_back(token[0]);
            if (round_trace_enabled()) {
                std::fprintf(stderr, "round-trace: sampled prefill lane=%u pos=%zu token=%d (batched finish)\n",
                             sequence.lane, sequence.ledger.size() - 1, token[0]);
            }
            sequence.prefix_identity.append_generated(1, sequence.rope_delta);
            sequence.text_kv_valid          = prompt_tokens;
            sequence.tail_hidden_valid      = true;
            request.timings.vision_seconds  = vision_seconds;
            request.timings.prefill_seconds = std::max(0.0, staged.elapsed_seconds - vision_seconds);
            if (rewrite_checkpoint_capture) {
                const std::uint32_t frontier = rewrite_checkpoint_capture->frontier;
                if (frontier == 0 || frontier > prompt_tokens || sequence.text_kv_valid < frontier) {
                    throw std::logic_error("rewrite checkpoint was not materialized by Text prefill");
                }
                sequence.rewrite_checkpoint = RewriteCheckpoint{
                    .valid = true, .kind = rewrite_checkpoint_capture->kind, .frontier = frontier};
            }
            staged.prompt.release_all_media_payloads();
            request.prefill.reset();
            request.pending       = PendingCandidate{.kind          = PendingKind::Begin,
                                                     .base_E        = 0,
                                                     .base_S        = 0,
                                                     .prompt_tokens = prompt_tokens,
                                                     .produced      = 1};
            request.prompt_tokens = prompt_tokens - request.resumed_tokens;
            request.lifecycle     = Lifecycle::Pending;
            results.push_back(runtime::PrefillStepResult{
                .summary = summary,
                .round   = runtime::GeneratedRound{.tokens = token, .logprobs = logprob},
                .processed_prompt_tokens = 0,
                .complete                = true,
            });
        });
    return finished.size();
}

}  // namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS
