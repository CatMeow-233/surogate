// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Checkpoints of the CPU AdamW moments of cpu_training full fine-tuning (fork ledger T21), and the 8-bit form of
// those moments (fork ledger T38); see the header.

#include "surogate_fork/cpu_adamw_checkpoint.h"
#include "surogate_fork/cpu_resident_state.h"
#include "surogate_fork/cpu_step_pipeline.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

#include "utilities/safetensors.h"

namespace surogate_fork::cpu_adamw_checkpoint {

namespace {

//! Unset or empty: `fallback`; "0": false; anything else: true.
bool env_flag(const char* name, bool fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return fallback;
    return std::string_view(value) != "0";
}

//! Throws `message`, or with the opt-in prints it as a warning and returns.
void refuse_or_warn(const std::string& message) {
    if (!missing_state_allowed()) {
        throw std::runtime_error(message + " Set " + std::string(kAllowMissingStateEnv) +
                                 "=1 to resume anyway with zero moments for the missing tensors.");
    }
    std::fprintf(stderr,
                 "[surogate fork T21] WARNING: %s Resuming anyway (%s=1): the missing moments start at zero.\n",
                 message.c_str(),
                 kAllowMissingStateEnv);
}

const char* kNoStateCause =
    " It holds no CPU AdamW state: it was written by GPU training, by an optimizer other than adamw_8bit (adamw "
    "and normuon save no optimizer state), with SUROGATE_FORK_CPU_ADAMW_SAVE_STATE=0, or under cpu_training by a "
    "build without fork ledger T21, whose adam.m/adam.v files hold no moments (no tensors, or the unused 8-bit "
    "device state that every save after an earlier resume wrote). Resuming from it restarts the moments at zero "
    "while bias correction continues from the saved step, so the first updates are several times larger than in "
    "an uninterrupted run.";

const char* codec_text(std::int32_t format) {
    return format == kFormatVersion8 ? "8-bit codes (format 2, SUROGATE_FORK_CPU_ADAMW_8BIT=1)"
                                     : "FP32 moments (format 1, SUROGATE_FORK_CPU_ADAMW_8BIT unset)";
}

bool has_prefix(const std::string& name, const char* prefix) {
    return name.rfind(prefix, 0) == 0;
}

}  // namespace

Codec selected_codec() {
    return cpu_adamw_8bit_enabled() ? Codec::kFlash8 : Codec::kFp32;
}

bool save_state_enabled() {
    return env_flag(kSaveStateEnv, true);
}

bool missing_state_allowed() {
    return env_flag(kAllowMissingStateEnv, false);
}

std::vector<Slot> build_layout(const std::vector<Param>& params) {
    std::vector<Slot> slots;
    std::unordered_set<const std::byte*> stepped;
    std::size_t offset = 0;
    std::size_t groups = 0;
    for (const auto& param : params) {
        if (param.master == nullptr) {
            throw std::logic_error("cpu_adamw_checkpoint::build_layout: no master for " + param.name);
        }
        const Tensor& master = *param.master;
        if (master.Data && !stepped.insert(master.Data).second) continue;
        Slot slot;
        slot.name = param.name;
        slot.shape.assign(master.Sizes.begin(), master.Sizes.begin() + master.Rank);
        slot.offset = offset;
        slot.n = master.nelem();
        slot.group_offset = groups;
        offset += slot.n;
        groups += flash8_groups(slot.n);
        slots.push_back(std::move(slot));
    }
    return slots;
}

MomentContainer::MomentContainer(const char* prefix, const char* prefix8, const char* scales_prefix8)
    : mPrefix(prefix),
      mPrefix8(prefix8),
      mScalesPrefix8(scales_prefix8) {
}

void MomentContainer::bind(const std::vector<Slot>* slots, std::vector<float>* data) {
    mSlots = slots;
    mData = data;
    mCodes = nullptr;
    mScales = nullptr;
    mFormat = mBoundFormat = kFormatVersion;
}

void MomentContainer::bind_flash8(const std::vector<Slot>* slots,
                                  std::byte* codes,
                                  ETensorDType code_dtype,
                                  std::uint16_t* scales) {
    mSlots = slots;
    mData = nullptr;
    mCodes = codes;
    mCodeDType = code_dtype;
    mScales = scales;
    mFormat = mBoundFormat = kFormatVersion8;
}

void MomentContainer::set_loading(bool loading) {
    mLoading = loading;
}

void MomentContainer::iterate_tensors(const std::function<void(std::string, const TensorShard&)>& callback) {
    // T122: a pipelined CPU update may still be writing the moments; a save or a load waits for it.
    cpu_step_pipeline::drain_all();
    if (mSlots == nullptr || (mData == nullptr && mCodes == nullptr)) return;
    if (!mLoading && !save_state_enabled()) return;
    // T138: the device copies of resident slots are the current ones; this array gets them back first.
    if (mBoundFormat == kFormatVersion) cpu_resident_state::moments_to_host(mData);
    callback(kFormatTensor,
             TensorShard(Tensor::from_pointer(reinterpret_cast<std::byte*>(&mFormat),
                                              /*device=*/-1,
                                              ETensorDType::INT32,
                                              std::array<long, 1>{1})));
    if (mBoundFormat == kFormatVersion8) {
        for (const auto& slot : *mSlots) {
            callback(mPrefix8 + slot.name,
                     TensorShard(Tensor::from_pointer(mCodes + slot.offset, /*device=*/-1, mCodeDType, slot.shape)));
            callback(mScalesPrefix8 + slot.name,
                     TensorShard(Tensor::from_pointer(reinterpret_cast<std::byte*>(mScales + slot.group_offset),
                                                      /*device=*/-1,
                                                      ETensorDType::FP16,
                                                      std::array<long, 1>{static_cast<long>(flash8_groups(slot.n))})));
        }
        return;
    }
    for (const auto& slot : *mSlots) {
        if (slot.offset + slot.n > mData->size()) {
            throw std::logic_error("cpu_adamw_checkpoint: the moments of " + slot.name + " lie outside the state");
        }
        callback(mPrefix + slot.name,
                 TensorShard(Tensor::from_pointer(reinterpret_cast<std::byte*>(mData->data() + slot.offset),
                                                  /*device=*/-1,
                                                  ETensorDType::FP32,
                                                  slot.shape)));
    }
}

CpuAdamWCheckpoint::CpuAdamWCheckpoint()
    : mMomentum(kMomentPrefix, kMoment8Prefix, kMoment8ScalesPrefix),
      mVariance(kVariancePrefix, kVariance8Prefix, kVariance8ScalesPrefix) {
}

void CpuAdamWCheckpoint::initialize(optimizers::CPUAdamWState& state, const std::vector<Param>& params, Codec codec) {
    if (mState != nullptr) return;
    if (state.initialized) {
        throw std::logic_error("cpu_adamw_checkpoint: the CPU AdamW state was allocated without its layout");
    }
    mSlots = build_layout(params);
    std::size_t total = 0;
    std::size_t groups = 0;
    for (const auto& slot : mSlots) {
        total += slot.n;
        groups += flash8_groups(slot.n);
    }
    mCodec = codec;
    if (codec == Codec::kFlash8) {
        // T38: the 8-bit state only; the FP32 vectors stay empty (8 B/param less host memory).
        mFlash8.m.resize(total);
        mFlash8.v.resize(total);
        mFlash8.m_scales.resize(groups);
        mFlash8.v_scales.resize(groups);
        for (const auto& slot : mSlots) {
            flash8_init(flash8_state(slot), slot.n);
        }
        state.total_params = total;
        state.initialized = true;
        mState = &state;
        mMomentum.bind_flash8(&mSlots,
                              reinterpret_cast<std::byte*>(mFlash8.m.data()),
                              ETensorDType::INT8,
                              mFlash8.m_scales.data());
        mVariance.bind_flash8(&mSlots,
                              reinterpret_cast<std::byte*>(mFlash8.v.data()),
                              ETensorDType::BYTE,
                              mFlash8.v_scales.data());
        return;
    }
    state.m.resize(total, 0.0f);
    state.v.resize(total, 0.0f);
    state.total_params = total;
    state.initialized = true;
    mState = &state;
    mMomentum.bind(&mSlots, &state.m);
    mVariance.bind(&mSlots, &state.v);
}

Flash8State CpuAdamWCheckpoint::flash8_state(const Slot& slot) {
    if (mCodec != Codec::kFlash8 || slot.offset + slot.n > mFlash8.m.size() ||
        slot.group_offset + flash8_groups(slot.n) > mFlash8.m_scales.size()) {
        throw std::logic_error("cpu_adamw_checkpoint: no 8-bit state for " + slot.name);
    }
    return {mFlash8.m.data() + slot.offset,
            mFlash8.v.data() + slot.offset,
            mFlash8.m_scales.data() + slot.group_offset,
            mFlash8.v_scales.data() + slot.group_offset};
}

void CpuAdamWCheckpoint::step_8bit(const Slot& slot,
                                   Tensor& master,
                                   const Tensor& grad,
                                   float lr,
                                   float beta1,
                                   float beta2,
                                   int step,
                                   float eps,
                                   float weight_decay,
                                   float grad_scale) {
    prepare_8bit(slot, master, grad, lr, beta1, beta2, step, eps, weight_decay, grad_scale)();
}

std::function<void()> CpuAdamWCheckpoint::prepare_8bit(const Slot& slot,
                                                       const Tensor& master,
                                                       const Tensor& grad,
                                                       float lr,
                                                       float beta1,
                                                       float beta2,
                                                       int step,
                                                       float eps,
                                                       float weight_decay,
                                                       float grad_scale) {
    const Flash8State st = flash8_state(slot);
    // cpu_adamw.cpp's bias corrections, so that both codecs see the same scalars.
    const Flash8Step s{lr,
                       beta1,
                       beta2,
                       1.0f - std::pow(beta1, static_cast<float>(step)),
                       1.0f - std::pow(beta2, static_cast<float>(step)),
                       eps,
                       weight_decay,
                       grad_scale};
    const std::size_t n = slot.n;
    if (static_cast<std::size_t>(master.nelem()) != n || static_cast<std::size_t>(grad.nelem()) != n) {
        throw std::logic_error("cpu_adamw_checkpoint::step_8bit: " + slot.name + " does not match its slot");
    }
    // The checks above and the dtype choice below run when the call is prepared; the returned call only computes
    // (fork ledger T122 runs it on a worker thread).
    void* p = master.Data;
    const void* g = grad.Data;
    if (master.DType == ETensorDType::FP32 && grad.DType == ETensorDType::FP32) {
        return [p, g, st, n, s] {
            flash8_step_f32(static_cast<float*>(p), static_cast<const float*>(g), st, n, s);
        };
    } else if (master.DType == ETensorDType::FP32 && grad.DType == ETensorDType::BF16) {
        return [p, g, st, n, s] {
            flash8_step_bf16_grad(static_cast<float*>(p), g, st, n, s);
        };
    } else if (master.DType == ETensorDType::BF16 && grad.DType == ETensorDType::BF16) {
        return [p, g, st, n, s] {
            flash8_step_bf16_param(p, g, st, n, s);
        };
    }
    throw std::runtime_error("cpu_adamw_checkpoint::step_8bit: unsupported dtype combination for " + slot.name +
                             " (master=" + std::to_string(static_cast<int>(master.DType)) +
                             ", grad=" + std::to_string(static_cast<int>(grad.DType)) + ")");
}

void CpuAdamWCheckpoint::begin_load() {
    if (mState == nullptr) {
        throw std::logic_error("cpu_adamw_checkpoint::begin_load before initialize");
    }
    mMomentum.set_format(0);
    mVariance.set_format(0);
    mMomentum.set_loading(true);
    mVariance.set_loading(true);
    mMomentum.set_checked(false);
    mVariance.set_checked(false);
    mLoadPending = true;
    cpu_resident_state::host_moments_changed();  // T138: the load writes the host arrays; the next step uploads them
}

void CpuAdamWCheckpoint::finish_load() {
    if (!mLoadPending) return;
    mLoadPending = false;
    cpu_resident_state::host_moments_changed();  // T138, as in begin_load
    mMomentum.set_loading(false);
    mVariance.set_loading(false);
    const std::int32_t m_format = mMomentum.format();
    const std::int32_t v_format = mVariance.format();
    const std::int32_t expected = mMomentum.bound_format();
    mMomentum.set_format(expected);
    mVariance.set_format(expected);
    for (const std::int32_t format : {m_format, v_format}) {
        if (format != 0 && format != expected) {
            std::string message = "The checkpoint's CPU AdamW state has format version " + std::to_string(format) +
                                  "; this run reads version " + std::to_string(expected) + " only (" +
                                  codec_text(expected) + ").";
            if (format == kFormatVersion || format == kFormatVersion8) {
                message += std::string(" The checkpoint holds ") + codec_text(format) +
                           ": resume with that setting; the formats are not converted.";
            }
            throw std::runtime_error(message);
        }
    }
    // A file without the tag has been refused (or, opted in, reported) by require_complete(); this covers a
    // caller that read the files without it.
    const bool m_unreported = m_format == 0 && !mMomentum.checked();
    const bool v_unreported = v_format == 0 && !mVariance.checked();
    if (m_unreported || v_unreported) {
        refuse_or_warn(std::string("The checkpoint's ") + (m_unreported ? "adam.m" : "adam.v") + " file has no " +
                       kFormatTensor + "." + kNoStateCause);
    }
}

void require_complete(const std::string& file_name, ITensorContainer& container) {
    auto* moments = dynamic_cast<MomentContainer*>(&container);
    if (moments == nullptr) return;

    std::vector<std::string> expected;
    moments->iterate_tensors(
        [&expected](std::string name, const TensorShard&) { expected.push_back(std::move(name)); });
    if (expected.empty()) return;
    moments->set_checked(true);

    std::unordered_set<std::string> present;
    {
        SafeTensorsReader reader(file_name);
        for (const auto& entry : reader.entries()) {
            present.insert(entry.name());
        }
    }
    std::vector<std::string> missing;
    for (const auto& name : expected) {
        if (!present.contains(name)) missing.push_back(name);
    }
    if (missing.empty()) return;

    // T38: the file holds the state of the other codec. Refused whatever the opt-in says: zero moments would be
    // wrong, and the formats are not converted.
    const std::int32_t run_format = moments->bound_format();
    bool other_codec = false;
    for (const auto& name : present) {
        other_codec = other_codec || (run_format == kFormatVersion8
                                          ? has_prefix(name, kMomentPrefix) || has_prefix(name, kVariancePrefix)
                                          : has_prefix(name, "cpu_adamw8."));
    }
    if (other_codec) {
        const std::int32_t file_format = run_format == kFormatVersion8 ? kFormatVersion : kFormatVersion8;
        throw std::runtime_error(file_name + " holds the CPU AdamW state as " + codec_text(file_format) +
                                 ", and this run keeps it as " + codec_text(run_format) +
                                 ". Resume with the setting the checkpoint was written with; the formats are not "
                                 "converted.");
    }

    std::string message = file_name + " lacks " + std::to_string(missing.size()) + " of the " +
                          std::to_string(expected.size()) + " CPU AdamW tensors this cpu_training run resumes into (";
    constexpr std::size_t kNamed = 3;
    for (std::size_t i = 0; i < missing.size() && i < kNamed; ++i) {
        message += (i ? ", " : "") + missing[i];
    }
    message += missing.size() > kNamed ? ", ...)." : ").";
    if (!present.contains(kFormatTensor)) {
        message += kNoStateCause;
    } else {
        message += " Its CPU AdamW state covers other parameters: another model, or another set of trainable "
                   "parameters.";
    }
    refuse_or_warn(message);
}

}  // namespace surogate_fork::cpu_adamw_checkpoint
