// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// The weight-gradient lane of a matmul backward (fork ledger T147).
//
//   SUROGATE_FORK_BWD_WGRAD_STREAM=1   (default unset/"0": upstream, dgrad and wgrad one after the other)
//
// A linear's backward is two GEMMs on one stream: dgrad dX = dY W and wgrad dW = X^T dY. Neither reads the other's
// output, so with the switch on the wgrad half (in fp8-hybrid also its quantize-and-transpose of X, the transpose of
// the E5M2 dY and its scale copy, and the bias reduction) runs on a second stream, the lane, beside the dgrad half:
// at M = 4096 most block GEMMs end in a partial wave on 170 SMs, and the other half's CTAs can fill it.
//
// The protocol (class BasicPair, one object per recipe call that computes a weight gradient):
//   - construction records the lane's fork event on the caller's stream after everything the call has issued so
//     far (in fp8-hybrid: the E5M2 quantization of dY that both halves read) and makes the lane wait for it;
//   - the wgrad half is issued on stream() with workspace(upstream): the lane's own cuBLASLt workspace, of the same
//     size as the run state's, so cuBLASLt's heuristics (and the fork's autotune key, which carries the workspace
//     size) choose the same algorithm, and two concurrent GEMMs never share split-K scratch;
//   - hold() keeps the dgrad half's stack temporaries allocated until the join: the stack is LIFO and freed on the
//     host, so a temporary the dgrad half frees before the wgrad half allocates would otherwise be handed to the
//     wgrad half while the dgrad GEMM may still read it;
//   - join() (or the destructor, on an exception) records the lane's join event on the lane, makes the caller's
//     stream wait for it, then frees the held temporaries in the order they were held. The call therefore returns
//     with the caller's stream ordered after both halves, exactly as upstream's serial order leaves it: every later
//     op (activation backward, LoRA, the backward hooks and per-layer reductions, the optimizer) sees the same state.
//
// Bits: each kernel gets the same inputs, the same algorithm and the same beta as upstream, and each weight-gradient
// buffer keeps one writer per call, in upstream's call order; nothing in the dgrad half reads what the wgrad half
// writes, or the reverse (upstream's serial order would already be wrong if dX aliased X, dY or dW). Under a CUDA
// graph capture the events become edges of the captured graph (the lane joins the capture at the fork and leaves
// it at the join), so captured and eager runs issue the same work.
//
// This header has no CUDA dependency: BasicPair is a template over the stream API so that the host probe
// (fork/patches/tests/native/test_wgrad_lane.py) drives it, and the real recipe bodies, with a stream model that
// detects unordered accesses. The CUDA side is surogate_fork/wgrad_lane_runtime.h and fork/native/src/wgrad_lane.cpp.

#pragma once

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace surogate_fork::wgrad_lane {

inline constexpr const char* kVar = "SUROGATE_FORK_BWD_WGRAD_STREAM";

/// "1" on; unset, "" or "0" off; anything else throws std::invalid_argument naming the variable.
inline bool parse_switch(const char* raw) {
    if (raw == nullptr || raw[0] == '\0') return false;
    const std::string v(raw);
    if (v == "0") return false;
    if (v == "1") return true;
    throw std::invalid_argument(std::string(kVar) + "='" + v + "': expected unset, 0 or 1");
}

/// Api provides: Stream, Event, Tensor, Lane (with members side, fork, join), static Lane* find(Stream main),
/// static void record(Event, Stream), static void wait(Stream, Event), static Tensor& workspace(Lane&).
template <class Api>
class BasicPair {
public:
    using Stream = typename Api::Stream;
    using Tensor = typename Api::Tensor;
    using Lane = typename Api::Lane;
    static constexpr int kMaxHeld = 4;

    /// `wgrad`: this call computes a weight gradient. Without one, or without a lane for `main`, the pair is inactive
    /// and every accessor returns upstream's stream and workspace.
    BasicPair(Stream main, bool wgrad) : mMain(main), mLane(wgrad ? Api::find(main) : nullptr) {
        if (mLane) {
            Api::record(mLane->fork, mMain);
            Api::wait(mLane->side, mLane->fork);
        }
    }
    BasicPair(const BasicPair&) = delete;
    BasicPair& operator=(const BasicPair&) = delete;

    ~BasicPair() {
        if (!mLane || mJoined) return;
        // An exception left the call: order the streams again, free nothing (the stack is unwound by its owner).
        try {
            Api::record(mLane->join, mLane->side);
            Api::wait(mMain, mLane->join);
        } catch (...) {
        }
    }

    [[nodiscard]] bool active() const { return mLane != nullptr; }

    /// The stream of the wgrad half.
    [[nodiscard]] Stream stream() const { return mLane ? mLane->side : mMain; }

    /// The cuBLASLt workspace of the wgrad half.
    Tensor& workspace(Tensor& upstream) const { return mLane ? Api::workspace(*mLane) : upstream; }

    /// Keeps two stack temporaries of the dgrad half allocated until join(). True when held: the caller must not
    /// free them. Inactive: false, the caller frees them as upstream does.
    bool hold(const Tensor& first, const Tensor& second) {
        if (!mLane) return false;
        if (mJoined || mHeld + 2 > kMaxHeld) {
            throw std::logic_error("wgrad_lane::BasicPair::hold: joined already, or more than four temporaries");
        }
        mHeldTensors[mHeld++] = first;
        mHeldTensors[mHeld++] = second;
        return true;
    }

    /// Orders the caller's stream after the wgrad half, then frees the held temporaries (in the order held).
    template <class RunState>
    void join(RunState& rs) {
        if (!mLane || mJoined) return;
        Api::record(mLane->join, mLane->side);
        Api::wait(mMain, mLane->join);
        mJoined = true;
        for (int i = 0; i < mHeld; ++i) {
            rs.temp_free(mHeldTensors[static_cast<std::size_t>(i)]);
        }
        mHeld = 0;
    }

private:
    Stream mMain;
    Lane* mLane;
    bool mJoined = false;
    int mHeld = 0;
    std::array<Tensor, kMaxHeld> mHeldTensors{};
};

}  // namespace surogate_fork::wgrad_lane
