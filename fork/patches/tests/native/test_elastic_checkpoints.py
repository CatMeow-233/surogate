"""Ledger topic T68 (conversation checkpoints charged by use: a one-slot floor, the rest through the gate), runnable
without CUDA.

With SUROGATE_FORK_SERVE_ELASTIC_CHECKPOINTS=1 the checkpoint ElasticKvRegion (decoder_state.cpp) commits one slot
instead of one per lane and runs under overcommit, device_reservation_bytes (layouts_impl.h) charges that one slot,
and a slot past it is mapped only when surogate_fork::elastic_checkpoints::gate_admits and then the region's own
try_entitle agree (surogate_fork/elastic_checkpoints.h).

The probe compiles the commitment ledger, try_entitle and set_entitled_pages as they stand in
core/elastic_kv_region.cu, with stub regions, as host C++ and uses them as the oracle:
- gate_admits says yes exactly when try_entitle would, over random ledger states (other regions' caps and mappings,
  this region's floor, entitlement and mapping, free memory, headroom), and a refusal by the fork's gate leaves no
  device-pressure mark (try_entitle records one on every refusal);
- a 27B-sized scenario at 128 lanes: the startup charge is one 76 MiB slot instead of 9.5 GiB, checkpoints are granted
  while the free memory covers the other regions' outstanding bytes plus the growth plus the headroom and refused
  after that, and a release gives the entitlement back (keeping at most one probe slot).
The pins check the hooks and the premises the fallback rests on: a refused acquisition is the existing "no
checkpoint" path, and the restore that throws when its slot is gone is admitted only after can_acquire_checkpoint.
Checkpoint hits, recomputed turns and startup on the card are GPU-unverified; fork/docs/performance.md gives the
5090 check.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
FORK_INCLUDE = REPO / "fork/native/include"
REGION = REPO / "csrc/src/serve/core/elastic_kv_region.cu"
DECODER = REPO / "csrc/src/serve/family/impl/state/decoder_state.cpp"
RUNTIME = REPO / "csrc/src/serve/family/impl/runtime"
LAYOUTS = RUNTIME / "layouts_impl.h"
PROGRAM = RUNTIME / "program_impl.h"

MIB = 1 << 20
# Qwen3.6-27B: 48 GDN layers of 48 value heads x 128 x 128 BF16 states, conv 10240 channels x 3 columns BF16.
SLOT_27B_RAW = 48 * 48 * 128 * 128 * 2 + 48 * 10240 * 3 * 2
SLOT_27B = -(-SLOT_27B_RAW // (2 * MIB)) * (2 * MIB)


def definition(path: Path, signature: str) -> str:
    text = path.read_text(encoding="utf-8")
    match = re.search(signature + r"[^;{]*\{", text)
    assert match, f"{path.relative_to(REPO)}: no definition matching {signature!r}"
    depth = 1
    for end in range(match.end(), len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            return text[match.start() : end + 1]
    raise AssertionError(f"{path.relative_to(REPO)}: unbalanced braces after {signature!r}")


def squash(text: str) -> str:
    return " ".join(text.split())


def ledger_source() -> str:
    text = REGION.read_text(encoding="utf-8")
    start = text.index("// The process-wide commitment ledger")
    end = text.index("std::size_t region_device_free_bytes(int device) noexcept")
    end = text.index("\n", end) + 1
    return text[start:end]


PRELUDE = r"""
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <vector>
#include <cstdlib>
#include "surogate_fork/elastic_checkpoints.h"

namespace sinfer {
static std::size_t g_free = 0;    // what the device has free, as device_budget_free_bytes reports it
static int g_reserve_releases = 0;
inline std::size_t device_budget_free_bytes(int) noexcept { return g_free; }

class ElasticKvRegion {  // the members try_entitle and set_entitled_pages read
public:
    struct Spec {
        int device = 0;
        std::uint32_t granule_pages = 1;
        bool overcommit = false;
        std::size_t headroom_bytes = 0;
        std::size_t (*free_bytes_probe)() = nullptr;
    };
    struct Impl { Spec spec; std::size_t granule_bytes = 0; };
    explicit ElasticKvRegion(Spec spec, std::size_t granule_bytes);
    ~ElasticKvRegion();
    bool try_entitle(std::uint32_t pages) noexcept;
    void set_entitled_pages(std::uint32_t pages) noexcept;
    void release_reserve() noexcept { ++g_reserve_releases; }
    std::size_t mapped_bytes() const noexcept;
    void map(std::size_t bytes);
    void unmap(std::size_t bytes);
    std::unique_ptr<Impl> impl_;
};

namespace {
"""

MIDDLE = r"""
}  // namespace

ElasticKvRegion::ElasticKvRegion(Spec spec, std::size_t granule_bytes) : impl_(new Impl{spec, granule_bytes}) {}
ElasticKvRegion::~ElasticKvRegion() { ledger().erase(impl_.get()); }
std::size_t ElasticKvRegion::mapped_bytes() const noexcept { return ledger()[impl_.get()].mapped; }
void ElasticKvRegion::map(std::size_t bytes) { ledger()[impl_.get()].mapped += bytes; g_free -= bytes; }
void ElasticKvRegion::unmap(std::size_t bytes) { ledger()[impl_.get()].mapped -= bytes; g_free += bytes; }
std::size_t elastic_kv_unmapped_commitment(int device) noexcept { return outstanding_on(device, nullptr); }
std::size_t pressure_count() { return pressure_marks().size(); }
void clear_pressure() { pressure_marks().clear(); }
"""

MAIN = r"""
}  // namespace sinfer

using namespace sinfer;
namespace ec = surogate_fork::elastic_checkpoints;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %d: %s\n", __LINE__, #c); return 1; } } while (0)

constexpr std::size_t MiB = std::size_t{1} << 20;

// A region with a committed cap, an entitlement and a mapping: a ledger row.
void set_row(ElasticKvRegion& r, std::size_t cap, std::size_t entitled, std::size_t mapped) {
    ledger()[r.impl_.get()] = Commitment{0, cap, entitled, mapped, &r};
}

int main() {
    // --- the fork's gate against try_entitle, over random states ----------------------------------------------
    std::mt19937_64 rng(5);
    std::uint64_t yes = 0, no = 0;
    for (int trial = 0; trial < 200000; ++trial) {
        const std::size_t slot = (1 + rng() % 40) * 2 * MiB;
        const std::size_t headroom = (rng() % 3) * 512 * MiB;
        ElasticKvRegion kv({0, 16, false, 0, nullptr}, 32 * MiB);
        ElasticKvRegion other({0, 1, true, 0, nullptr}, 8 * MiB);
        ElasticKvRegion ckpt({0, 1, true, headroom, nullptr}, slot);
        set_row(kv, (rng() % 20000) * MiB, 0, 0);
        ledger()[kv.impl_.get()].mapped = rng() % (ledger()[kv.impl_.get()].cap + 1);
        set_row(other, (rng() % 2000) * MiB, (rng() % 4000) * MiB, (rng() % 3000) * MiB);
        const std::uint32_t floor = 1, held = static_cast<std::uint32_t>(rng() % 30);
        const std::uint32_t entitled = std::max<std::uint32_t>(held, held + static_cast<std::uint32_t>(rng() % 2));
        const std::size_t mapped = held * slot + (rng() % 3 == 0 ? slot : 0);  // an unmap still in flight
        set_row(ckpt, floor * slot, entitled * slot, mapped);
        g_free = (rng() % 40000) * MiB;
        const std::uint32_t next = held + 1;
        ec::GateInputs in{.slot_bytes = slot, .floor_slots = floor, .entitled_slots = entitled, .next_slots = next,
                          .mapped_bytes = mapped, .unmapped_commitment = elastic_kv_unmapped_commitment(0),
                          .headroom_bytes = headroom, .free_bytes = g_free};
        const bool fork = ec::gate_admits(in);
        clear_pressure();
        const Commitment before = ledger()[ckpt.impl_.get()];
        const bool oracle = ckpt.try_entitle(next);
        CHECK(fork == oracle);
        CHECK(oracle == (pressure_count() == 0));
        ledger()[ckpt.impl_.get()] = before;
        // The fork's entitle(): no pressure mark when it refuses, the ledger's entitlement when it grants.
        clear_pressure();
        std::uint32_t mirror = entitled;
        const bool granted = ec::entitle(ckpt, mirror, slot, 128, next, headroom,
                                         [] { return elastic_kv_unmapped_commitment(0); }, [] { return std::size_t{0}; }, [] { return g_free; });
        CHECK(granted == oracle && pressure_count() == 0);
        CHECK(ledger()[ckpt.impl_.get()].entitled == mirror * slot);
        CHECK(granted ? mirror == next : mirror == entitled);
        (granted ? yes : no) += 1;
        // With a derived-plane reserve outstanding the gate answers as try_entitle would with that much
        // less free memory: stricter, never looser, and still without a pressure mark when it refuses.
        const std::size_t reserve = (rng() % 4) * 1024 * MiB;
        ec::GateInputs kept = in;
        kept.derived_reserve = reserve;
        const std::size_t real_free = g_free;
        g_free = real_free > reserve ? real_free - reserve : 0;
        ledger()[ckpt.impl_.get()] = before;
        clear_pressure();
        const bool shifted = ckpt.try_entitle(next);
        ledger()[ckpt.impl_.get()] = before;
        g_free = real_free;
        if (real_free >= reserve) { CHECK(ec::gate_admits(kept) == shifted); }
        CHECK(!ec::gate_admits(kept) || fork);
        clear_pressure();
        std::uint32_t mirror2 = entitled;
        const bool granted2 = ec::entitle(ckpt, mirror2, slot, 128, next, headroom,
                                          [] { return elastic_kv_unmapped_commitment(0); },
                                          [reserve] { return reserve; }, [] { return g_free; });
        CHECK(granted2 == ec::gate_admits(kept) && pressure_count() == 0);
        ledger()[ckpt.impl_.get()] = before;
    }
    std::printf("gate: %llu granted, %llu refused, all equal to try_entitle\n", (unsigned long long)yes,
                (unsigned long long)no);
    CHECK(yes > 1000 && no > 1000);

    // --- the 27B at 128 lanes -----------------------------------------------------------------------------------
    const std::size_t slot = SLOT_27B;
    CHECK(ec::cap_pages(128, false) == 128 && ec::cap_pages(128, true) == 1 && ec::cap_pages(1, true) == 1);
    CHECK(ec::device_charge_bytes(slot, 128, false) == 128 * slot);
    CHECK(ec::device_charge_bytes(slot, 128, true) == slot);
    CHECK(ec::device_charge_bytes(slot, 8, true) == slot);   // SUROGATE_SERVE_CONVERSATION_CHECKPOINTS=8
    CHECK(ec::device_charge_bytes(0, 128, true) == 0);       // no recurrent state, no region
    std::printf("charge at 128 lanes: upstream %zu MiB, elastic %zu MiB\n", 128 * slot / MiB, slot / MiB);

    const std::size_t headroom = 1024 * MiB;
    ElasticKvRegion kv({0, 16, false, 0, nullptr}, 32 * MiB);
    ElasticKvRegion ckpt({0, 1, true, headroom, nullptr}, slot);
    set_row(kv, 3200 * MiB, 0, 0);  // the KV pool's committed cap, nothing mapped yet
    set_row(ckpt, slot, 0, 0);      // the floor
    const std::size_t spare = 2000 * MiB;  // what is free beyond the KV cap and the headroom
    g_free = 3200 * MiB + headroom + spare;
    std::uint32_t entitled = 0, held = 0;
    clear_pressure();
    for (;;) {
        if (held == 128) break;
        if (!ec::entitle(ckpt, entitled, slot, 128, held + 1, headroom,
                         [] { return elastic_kv_unmapped_commitment(0); }, [] { return std::size_t{0}; }, [] { return g_free; })) break;
        ckpt.map(slot);
        ++held;
        CHECK(entitled == held);
    }
    // The floor maps without asking; past it each slot needs the KV's unmapped cap + the slot + the headroom
    // free, so every checkpoint, the floor's too, comes out of what is free beyond the KV cap and the headroom.
    const std::size_t expect = std::max<std::size_t>(1, spare / slot);
    std::printf("27B, 128 lanes, %zu MiB spare: %u checkpoints granted (expected %zu), pressure marks %zu\n",
                spare / MiB, held, expect, pressure_count());
    CHECK(held == static_cast<std::uint32_t>(std::min<std::size_t>(expect, 128)) && pressure_count() == 0);
    // KV pages mapped within the KV cap move nothing: the gate counts the cap as spoken for either way.
    kv.map(1600 * MiB);
    std::uint32_t probe = entitled;
    CHECK(!ec::entitle(ckpt, probe, slot, 128, held + 1, headroom,
                       [] { return elastic_kv_unmapped_commitment(0); }, [] { return std::size_t{0}; }, [] { return g_free; }));
    // A release gives the entitlement back; a probe granted for a restore keeps one slot.
    ckpt.unmap(slot); --held;
    ec::settle(ckpt, entitled, held);
    CHECK(entitled == held + 1 && ledger()[ckpt.impl_.get()].entitled == (held + 1) * slot);
    ckpt.unmap(slot); --held;
    ec::settle(ckpt, entitled, held);
    CHECK(entitled == held + 1);
    CHECK(ec::entitlement_after_release(10, 4) == 5 && ec::entitlement_after_release(3, 4) == 4 &&
          ec::entitlement_after_release(5, 4) == 5);
    // The restore after a probe maps within the entitlement the probe recorded, whatever is free then.
    std::uint32_t restore = entitled;
    CHECK(ec::entitle(ckpt, restore, slot, 128, held + 1, headroom, [] { return elastic_kv_unmapped_commitment(0); },
                      [] { return std::size_t{0}; }, [] { return std::size_t{0}; }));

    // --- --enforce-eager with W8 weights: the derived-plane reserve is not allocated yet -------------------------
    // The KV sizing left `projected` free for the planes, and no warmup derived them. Without the reserve in the
    // gate that memory went to checkpoints; with it, the floor is all until the planes are allocated.
    {
        ElasticKvRegion kv2({0, 16, false, 0, nullptr}, 32 * MiB);
        ElasticKvRegion c2({0, 1, true, headroom, nullptr}, slot);
        ledger().erase(kv.impl_.get());
        ledger().erase(ckpt.impl_.get());
        set_row(kv2, 3200 * MiB, 0, 0);
        set_row(c2, slot, 0, 0);
        const std::size_t projected = 3000 * MiB;
        static std::size_t planes = 0;
        planes = 0;
        g_free = 3200 * MiB + headroom + projected;   // the KV sizing left exactly the projection beyond the headroom
        setenv("SUROGATE_FORK_SERVE_ELASTIC_CHECKPOINTS", "1", 1);
        ec::note_derived_projection(0, projected, []() noexcept { return planes; });
        CHECK(ec::projections_noted(0) == 1 && ec::projections_noted(1) == 0 && ec::projections_noted(-1) == 0);
        CHECK(ec::derived_outstanding(0) == projected && ec::derived_outstanding(-1) == 0 &&
              ec::derived_outstanding(64) == 0 && ec::derived_outstanding(1) == 0);
        const auto grant_all = [&](bool with_reserve) {
            std::uint32_t e = 0, h = 0;
            ledger()[c2.impl_.get()] = Commitment{0, slot, 0, 0, &c2};
            const std::size_t start_free = g_free;
            while (h < 128 && ec::entitle(c2, e, slot, 128, h + 1, headroom,
                                          [] { return elastic_kv_unmapped_commitment(0); },
                                          [with_reserve] { return with_reserve ? ec::derived_outstanding(0) : 0; },
                                          [] { return g_free; })) {
                c2.map(slot);
                ++h;
            }
            for (std::uint32_t i = 0; i < h; ++i) { c2.unmap(slot); }
            g_free = start_free;
            return h;
        };
        const std::uint32_t without = grant_all(false);
        const std::uint32_t with = grant_all(true);
        std::printf("eager W8, %zu MiB of planes not derived yet: %u checkpoints without the reserve, %u with it\n",
                    projected / MiB, without, with);
        CHECK(without == std::max<std::size_t>(1, projected / slot) && with == 1);
        // The planes are derived (the registries take the bytes out of free memory): the reserve shrinks with them.
        planes = projected;
        g_free -= projected;
        CHECK(ec::derived_outstanding(0) == 0 && grant_all(true) == 1);
        // Planes partly derived: the reserve is what is still to come.
        planes = projected / 3;
        CHECK(ec::derived_outstanding(0) == projected - projected / 3);
        planes = projected - 1;
        CHECK(ec::derived_outstanding(0) == 1);
        // Planes past the projection saturate at zero; a projection of zero is no reserve at all.
        planes = projected + 64 * MiB;
        CHECK(ec::derived_outstanding(0) == 0);
        ec::note_derived_projection(0, 0, nullptr);  // device 0 sized again (second engine or rebuild): the warning
        CHECK(ec::derived_outstanding(0) == 0 && ec::projections_noted(0) == 2);
        // Spare memory beyond the projection is still granted with the reserve in place.
        planes = 0;
        ec::note_derived_projection(0, projected, []() noexcept { return planes; });
        g_free = 3200 * MiB + headroom + projected + 2000 * MiB;
        CHECK(grant_all(true) == std::max<std::size_t>(1, 2000 * MiB / slot));
    }
    std::printf("OK\n");
}
"""


def test_gate_matches_try_entitle_and_the_27b_scenario(tmp_path_factory):
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if not compiler:
        pytest.skip("no C++ compiler to build the ledger probe")
    source = (PRELUDE + ledger_source() + MIDDLE +
              definition(REGION, r"bool ElasticKvRegion::try_entitle\(") + "\n" +
              definition(REGION, r"void ElasticKvRegion::set_entitled_pages\(") + "\n" +
              MAIN.replace("SLOT_27B", str(SLOT_27B) + "ULL"))
    work = tmp_path_factory.mktemp("elastic_checkpoints")
    (work / "probe.cpp").write_text(source, encoding="utf-8")
    build = subprocess.run([compiler, "-std=c++20", "-O1", f"-I{FORK_INCLUDE}", str(work / "probe.cpp"),
                            "-o", str(work / "probe")], capture_output=True, text=True, timeout=120)
    assert build.returncode == 0, build.stderr[-3000:]
    run = subprocess.run([str(work / "probe")], capture_output=True, text=True, timeout=120)
    print(run.stdout)
    assert run.returncode == 0 and run.stdout.strip().endswith("OK"), run.stdout[-3000:] + run.stderr[-2000:]
    # A second engine sized on one device warns once that the reserve covers one engine a device.
    assert run.stderr.count("device 0 was sized again") == 1, run.stderr[-2000:]


def test_slot_size_of_the_27b():
    assert SLOT_27B_RAW == 78446592 and SLOT_27B == 76 * MIB
    assert 128 * SLOT_27B == 9728 * MIB and 127 * SLOT_27B == 9652 * MIB


def test_decoder_state_hooks():
    text = DECODER.read_text(encoding="utf-8")
    flat = squash(text)
    assert '#include "surogate_fork/elastic_checkpoints.h"' in text
    assert "bool elastic = surogate_fork::elastic_checkpoints::enabled();" in flat
    assert (".cap_pages = surogate_fork::elastic_checkpoints::cap_pages(plan.capacity, elastic), "
            ".overcommit = elastic, .headroom_bytes = elastic ? options.headroom_bytes : 0,") in flat
    acquire = squash(definition(DECODER, r"bool DecoderState::try_acquire_checkpoint\("))
    assert ("const bool gated = store.elastic && store.region; // ledger T68: past the floor, by the gate "
            "if (gated && !store.entitle(store.held() + 1)) { return false; }") in acquire
    assert ("} catch (const DeviceOutOfMemory&) { if (!gated) { throw; } store.settle_entitlement(); return false; }"
            in acquire)
    can = squash(definition(DECODER, r"bool DecoderState::can_acquire_checkpoint\("))
    assert "checkpoints_->entitle(checkpoints_->held() + 1)" in can
    release = squash(definition(DECODER, r"void DecoderState::release_checkpoint\("))
    assert "if (store.elastic && store.region) { store.settle_entitlement(); }" in release
    # The startup line prints turn-checkpoints=<capacity>x<reservation / capacity>: one slot's size, unchanged.
    charge = squash(definition(DECODER, r"std::size_t DecoderState::checkpoint_reservation_bytes\("))
    assert "return checkpoints_ ? checkpoints_->layout.reservation_bytes() : 0;" in charge


def test_reservation_hook():
    text = squash(LAYOUTS.read_text(encoding="utf-8"))
    assert ("checked_add(impl->graph_allowance_bytes, surogate_fork::elastic_checkpoints::device_charge_bytes( "
            "// ledger T68 impl->persistent.checkpoints.slot_bytes, impl->persistent.checkpoints.capacity), "
            '"conversation snapshot allowance")') in text
    # The layout keeps one possible slot per lane (the capacity), which sizes the region's virtual span only.
    assert "out.checkpoints.capacity = plan.max_concurrency;" in text


def test_premises():
    region = REGION.read_text(encoding="utf-8")
    # cap_pages = 0 means every page, so a floor of zero cannot be expressed: the fork commits one slot.
    assert "impl.spec.cap_pages != 0 ? impl.spec.cap_pages : impl.spec.page_count" in region
    entitle = squash(definition(REGION, r"bool ElasticKvRegion::try_entitle\("))
    assert "pressure_marks()[impl.spec.device] = PressureClock::now();" in entitle  # why the fork gates first
    program = PROGRAM.read_text(encoding="utf-8")
    flat = squash(program)
    # A capture that finds no slot defers; acquire_rewrite_checkpoint gives the LRU retained lane's first.
    assert ("if (request_plan.rewrite_checkpoint_action == RewriteCheckpointAction::CaptureNew && "
            "!acquire_rewrite_checkpoint(sequence)) { request_plan.rewrite_checkpoint_capture.reset(); "
            "request_plan.rewrite_checkpoint_action = RewriteCheckpointAction::DeferCapture; }") in flat
    lru = squash(definition(PROGRAM, r"bool ProgramImplCore::acquire_rewrite_checkpoint\("))
    assert "decoder->release_checkpoint(oldest->lane);" in lru and lru.endswith(
        "return decoder->try_acquire_checkpoint(sequence.lane); }")
    # Archived restores, the one path that throws without a slot, are admitted only after can_acquire_checkpoint.
    for name in ("can_admit_lane", "can_admit_lane_after_retained_eviction"):
        body = squash(definition(PROGRAM, rf"bool ProgramImplCore::{name}\("))
        assert "!decoder->can_acquire_checkpoint(lane)) { return false; }" in body, name
    for path in (RUNTIME / "prefix_cache_impl.h", RUNTIME / "host_tier_impl.h"):
        text = squash(path.read_text(encoding="utf-8"))
        assert "decoder->try_acquire_checkpoint(sequence.lane)" in text
        assert ("sequence.rewrite_checkpoint = {}; if (is_rewrite_checkpoint_restore(plan.reuse)) { throw "
                'std::logic_error("admitted prefix checkpoint lost its state slot"); }') in text, path.name
    calls = re.findall(r"try_acquire_checkpoint\(", "".join(
        p.read_text(encoding="utf-8") for p in RUNTIME.glob("*.h")))
    assert len(calls) == 4, "a new caller of try_acquire_checkpoint: check that it tolerates a refusal"


REGISTRY = REPO / "csrc/src/serve/targets/registry.cpp"
W8_PLANE = REPO / "csrc/src/serve/ops/linear/w8a8/w8fp8_plane.cu"
MARLIN_PLANE = REPO / "csrc/src/serve/ops/linear/marlin/marlin_plane.cu"


def test_derived_plane_reserve_hooks():
    # The KV sizing notes the projection it left free; the checkpoint gate counts what of it is not allocated yet.
    registry = squash(REGISTRY.read_text(encoding="utf-8"))
    assert '#include "surogate_fork/elastic_checkpoints.h"' in REGISTRY.read_text(encoding="utf-8")
    assert ("const std::size_t derived_residency_bytes = projected_derived_residency_bytes(binder, "
            "load_plan.materialization(), target_linear_policy<Target>());") in registry
    assert ("if (effective.elastic_kv_overcommit) { effective.elastic_kv = true; } "
            "surogate_fork::elastic_checkpoints::note_derived_projection( // ledger T68: the checkpoint gate keeps it "
            "device.device, derived_residency_bytes, []() noexcept { return ops::detail::w8_derived_plane_bytes() + "
            "ops::detail::marlin_plane_bytes(); }); auto sequence_planner =") in registry
    # One engine construction path notes it, after the projection and before the KV cache is sized.
    assert registry.count("note_derived_projection(") == 1
    construct = registry[registry.index("ConstructedTarget construct_registered("):]
    assert (construct.index("const std::size_t derived_residency_bytes =") <
            construct.index("note_derived_projection(") <
            construct.index("const runtime::SequenceCapacityCurve curve = sequence_planner.capacity_curve();"))
    decoder = squash(DECODER.read_text(encoding="utf-8"))
    assert ("[&] { return elastic_kv_unmapped_commitment(gate.device); }, "
            "[&] { return surogate_fork::elastic_checkpoints::derived_outstanding(gate.device); },") in decoder


def test_derived_plane_premises():
    # Why the reserve must be kept: with --enforce-eager no warmup derives the planes before serving ...
    program = PROGRAM.read_text(encoding="utf-8")
    assert "if (!use_cuda_graph) { return; }" in program
    # ... and a plane refused for want of free memory is refused for the rest of the process.
    w8 = W8_PLANE.read_text(encoding="utf-8")
    assert "free_bytes < 2 * (code_bytes + scale_bytes)) {" in squash(w8)
    assert "g_planes.emplace(weight.qdata, PlaneEntry{});  // do not retry every call" in w8
    assert "free_bytes < 2 * (b_bytes + s_bytes + gptq_bytes)" in MARLIN_PLANE.read_text(encoding="utf-8")
    # The two counters the gate subtracts are the ones graph preparation already treats as the planes' bytes.
    assert ("const std::size_t plane_bytes = ops::detail::w8_derived_plane_bytes() + "
            "ops::detail::marlin_plane_bytes() +") in squash(program)
