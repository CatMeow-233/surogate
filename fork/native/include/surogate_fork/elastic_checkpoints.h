// Fork-owned (ledger T68). Conversation checkpoints charged by use instead of in full at startup.
//
// Upstream (#115) keeps one turn checkpoint per lane: DecoderCheckpointLayout::capacity is
// max_concurrency (layouts_impl.h, persistent_layout), the checkpoint ElasticKvRegion commits
// capacity x slot_bytes as its cap in the process-wide elastic ledger (decoder_state.cpp,
// DecoderCheckpointStore; elastic_kv_region.cu commits the cap at construction), and the same
// bytes are part of device_reservation_bytes (layouts_impl.h, plan_sequence), which the KV
// capacity resolution subtracts before it sizes the cache. A slot costs what the lane's recurrent
// state does (Qwen3.6-27B: 48 x 48 x 128 x 128 x 2 B + 48 x 10240 x 3 x 2 B = 74.8 MiB, 76 MiB on
// the 2 MiB granule), so 128 lanes are charged 9.5 GiB although slots are mapped only while a
// lane holds one.
//
// SUROGATE_FORK_SERVE_ELASTIC_CHECKPOINTS=1 (read once per process; anything else keeps upstream):
//  - the region commits a floor of one slot (min(1, capacity)) and runs under overcommit, with
//    the engine's elastic headroom (SUROGATE_SERVE_ELASTIC_KV_HEADROOM_MIB, 1 GiB by default) as
//    the bytes its gate never maps into;
//  - device_reservation_bytes charges that floor (the startup line's `turn-checkpoints=NxS` still
//    reports the capacity and one slot's size, which do not change);
//  - a slot past the floor is mapped only when `gate_admits` says every elastic region's
//    outstanding bytes, the derived-plane reserve not allocated yet, this growth and the
//    headroom fit the memory free right now (ElasticKvRegion::try_entitle's test plus the
//    reserve, evaluated first so that a refusal does not flag device pressure, which would make
//    every executor on the card give up its retained lanes);
//  - the derived-plane reserve: the KV sizing (registry.cpp) leaves
//    projected_derived_residency_bytes free for the FP8/FP4 and Marlin planes derived lazily from
//    W8 weights, but that reserve is in no elastic ledger. Under --enforce-eager no warmup derives
//    them before serving, and the plane registries refuse a plane for the rest of the process when
//    less than twice its bytes are free (w8fp8_plane.cu), so a checkpoint mapped into the reserve
//    would push those GEMMs onto the slower W8 kernels for good. registry.cpp therefore notes the
//    projection per device (note_derived_projection), and the gate counts what of it the
//    registries have not allocated yet (derived_outstanding) as spoken for. The projection
//    over-estimates (1.5x the W8 bytes, partial adoption), so after warmup part of it stays
//    withheld: checkpoints never get memory the KV sizing did not give them;
//  - a refusal, and an out-of-memory while mapping, make try_acquire_checkpoint return false:
//    the lane goes on without a checkpoint, which is upstream's own answer when every slot is
//    taken (acquire_rewrite_checkpoint first takes the least recently used retained lane's).
//    can_acquire_checkpoint, which admission and planning read before an archived conversation
//    is restored into a lane, applies the same gate and records the entitlement it grants, so
//    the restore that follows maps within it.
// The capacity (how many lanes may hold one) is unchanged, and so is
// SUROGATE_SERVE_CONVERSATION_CHECKPOINTS=N. Results differ from upstream only where a lane that
// upstream would have checkpointed has none: its next turn then prefills from the last reusable
// frontier, which on NVFP4/FP8 weights can change tokens at near-ties.
// Single-stage engines only: under pipeline parallelism each stage gates on its own device, so
// two stages can disagree (one captures, one defers), and the pipeline instance then evicts the
// archived prefixes on every stage when the next turn's plans disagree.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace surogate_fork::elastic_checkpoints {

inline bool enabled() {
    static const bool on = [] {
        const char* value = std::getenv("SUROGATE_FORK_SERVE_ELASTIC_CHECKPOINTS");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return on;
}

/// Slots the region guarantees (its committed cap): all of them upstream, one when elastic.
inline std::uint32_t cap_pages(std::uint32_t capacity, bool elastic) noexcept {
    return elastic ? std::min<std::uint32_t>(1U, capacity) : capacity;
}
inline std::uint32_t cap_pages(std::uint32_t capacity) { return cap_pages(capacity, enabled()); }

/// What device_reservation_bytes charges for the checkpoints. Upstream: slot_bytes x capacity
/// (DecoderCheckpointLayout::reservation_bytes()).
inline std::size_t device_charge_bytes(std::size_t slot_bytes, std::uint32_t capacity, bool elastic) noexcept {
    return slot_bytes * cap_pages(capacity, elastic);
}
inline std::size_t device_charge_bytes(std::size_t slot_bytes, std::uint32_t capacity) {
    return device_charge_bytes(slot_bytes, capacity, enabled());
}

/// One decision of the checkpoint region's gate. The region has one plane and one slot per
/// granule, so a granule is a slot.
struct GateInputs {
    std::size_t slot_bytes          = 0;
    std::uint32_t floor_slots       = 0; ///< cap_pages(): the committed cap, in slots
    std::uint32_t entitled_slots    = 0; ///< what the region's ledger entry is entitled to
    std::uint32_t next_slots        = 0; ///< slots held once this one is mapped
    std::size_t mapped_bytes        = 0; ///< ElasticKvRegion::mapped_bytes()
    std::size_t unmapped_commitment = 0; ///< elastic_kv_unmapped_commitment(device): every region, this one too
    std::size_t derived_reserve     = 0; ///< derived_outstanding(device): planes the KV sizing left room for, not allocated yet
    std::size_t headroom_bytes      = 0;
    std::size_t free_bytes          = 0; ///< device_budget_free_bytes (or the test probe)
};

/// ElasticKvRegion::try_entitle's test, from the outside, plus the derived-plane reserve: within
/// the cap or the current entitlement always; past it, the other regions' outstanding bytes plus
/// the reserve plus this growth plus max(two granules, headroom) must fit the free memory. With
/// no reserve outstanding this is try_entitle's answer; with one, it is stricter, never looser.
inline bool gate_admits(const GateInputs& in) noexcept {
    const std::size_t bytes    = static_cast<std::size_t>(in.next_slots) * in.slot_bytes;
    const std::size_t cap      = static_cast<std::size_t>(in.floor_slots) * in.slot_bytes;
    const std::size_t entitled = static_cast<std::size_t>(in.entitled_slots) * in.slot_bytes;
    if (bytes <= cap || bytes <= entitled) { return true; }
    const std::size_t spoken_for = std::max(cap, entitled);
    const std::size_t mine       = spoken_for > in.mapped_bytes ? spoken_for - in.mapped_bytes : 0;
    const std::size_t others     = in.unmapped_commitment > mine ? in.unmapped_commitment - mine : 0;
    const std::size_t growth     = bytes > in.mapped_bytes ? bytes - in.mapped_bytes : 0;
    const std::size_t slack      = std::max(2 * in.slot_bytes, in.headroom_bytes);
    return others + in.derived_reserve + growth + slack <= in.free_bytes;
}

/// Bytes the plane registries hold now (w8_derived_plane_bytes() + marlin_plane_bytes(): the
/// current engine's planes on the current device); registry.cpp passes the function.
using AllocatedPlaneBytes = std::size_t (*)() noexcept;

namespace detail {
inline constexpr int kReserveDevices = 64;
struct DerivedReserve {
    std::atomic<std::size_t> projected{0};
    std::atomic<AllocatedPlaneBytes> allocated{nullptr};
    std::atomic<std::uint32_t> notes{0};  // sizings on the device so far, rebuilds included (for the warning)
};
inline std::array<DerivedReserve, kReserveDevices>& derived_reserves() noexcept {
    static std::array<DerivedReserve, kReserveDevices> reserves;
    return reserves;
}
}  // namespace detail

/// The KV sizing of an engine on `device` left `projected` bytes free for derived planes
/// (projected_derived_residency_bytes). The last engine sized on a device replaces the figure.
/// Recorded with the switch on only; off, nothing reads it.
///
/// One engine a device: the reserve holds one projection, and `allocated` reads the planes of the
/// engine current on the calling thread (engine_slot), so with several engines on one device (extra
/// models, replicas) an engine's gate subtracts its own planes from the last engine's projection
/// and never counts the other engines' outstanding planes: its reserve can fall short (with a
/// projection of 0 from an NVFP4/FP8 engine sized last it is 0), and a checkpoint can take memory a
/// lazily derived plane needed, whose weight then keeps the W8 kernels under --enforce-eager. The
/// second sizing on a device prints one warning; nothing else changes. The count is never
/// decremented (there is no teardown hook), so the same engine rebuilt in the process, or a
/// construction retried past this call, warns too although one engine holds the reserve: the
/// warning says the device was sized again, not that two engines are live.
inline void note_derived_projection(int device, std::size_t projected, AllocatedPlaneBytes allocated) noexcept {
    if (!enabled() || device < 0 || device >= detail::kReserveDevices) { return; }
    auto& reserve = detail::derived_reserves()[static_cast<std::size_t>(device)];
    if (reserve.notes.fetch_add(1, std::memory_order_relaxed) == 1) {
        std::fprintf(stderr,
                     "SUROGATE_FORK_SERVE_ELASTIC_CHECKPOINTS (ledger T68): device %d was sized again (a second "
                     "engine, or a rebuild of one); the derived-plane reserve covers the last engine sized on a "
                     "device, so if several engines are live there, checkpoints of the others may take memory "
                     "their W8 planes need\n",
                     device);
    }
    reserve.allocated.store(allocated, std::memory_order_relaxed);
    reserve.projected.store(projected, std::memory_order_release);
}

/// Engines sized on `device` with the switch on so far (a reload counts again).
inline std::uint32_t projections_noted(int device) noexcept {
    if (device < 0 || device >= detail::kReserveDevices) { return 0; }
    return detail::derived_reserves()[static_cast<std::size_t>(device)].notes.load(std::memory_order_relaxed);
}

/// What of the projection on `device` the registries have not allocated yet (saturating at 0).
inline std::size_t derived_outstanding(int device) noexcept {
    if (device < 0 || device >= detail::kReserveDevices) { return 0; }
    const auto& reserve        = detail::derived_reserves()[static_cast<std::size_t>(device)];
    const std::size_t projected = reserve.projected.load(std::memory_order_acquire);
    if (projected == 0) { return 0; }
    const AllocatedPlaneBytes allocated = reserve.allocated.load(std::memory_order_relaxed);
    const std::size_t held = allocated != nullptr ? allocated() : 0;
    return projected > held ? projected - held : 0;
}

/// The entitlement kept after a slot goes back: what is held, plus at most the one slot a
/// can_acquire_checkpoint probe granted for a restore that has not mapped yet.
inline std::uint32_t entitlement_after_release(std::uint32_t entitled, std::uint32_t held) noexcept {
    return std::max(held, std::min(entitled, held + 1U));
}

/// Entitle `region` (an ElasticKvRegion, or a test double with mapped_bytes() and
/// try_entitle()) to `next` slots: the fork's gate first, then the region's own, which records
/// the entitlement. `entitled` mirrors the region's ledger entry. `commitment`, `reserve` and
/// `free_bytes` are read only when `next` is past both the floor and the entitlement.
template <class Region, class Commitment, class Reserve, class FreeBytes>
bool entitle(Region& region, std::uint32_t& entitled, std::size_t slot_bytes, std::uint32_t capacity,
             std::uint32_t next, std::size_t headroom_bytes, Commitment commitment, Reserve reserve,
             FreeBytes free_bytes) noexcept {
    GateInputs in{.slot_bytes = slot_bytes, .floor_slots = cap_pages(capacity, true),
                  .entitled_slots = entitled, .next_slots = next};
    if (next > in.floor_slots && next > entitled) {
        in.mapped_bytes        = region.mapped_bytes();
        in.unmapped_commitment = commitment();
        in.derived_reserve     = reserve();
        in.headroom_bytes      = headroom_bytes;
        in.free_bytes          = free_bytes();
        if (!gate_admits(in)) { return false; }
    }
    if (!region.try_entitle(next)) { return false; }
    entitled = next;
    return true;
}

/// A slot went back: drop the entitlement to what is held (plus one pending probe slot).
template <class Region>
void settle(Region& region, std::uint32_t& entitled, std::uint32_t held) noexcept {
    entitled = entitlement_after_release(entitled, held);
    region.set_entitled_pages(entitled);
}

}  // namespace surogate_fork::elastic_checkpoints
