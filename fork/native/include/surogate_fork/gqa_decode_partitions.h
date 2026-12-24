#pragma once

// Decode attention on all SMs of an sm_12x card (ledger T95, T96; roadmap serve R9). The CUDA-free
// part: the two switches, how they are read, and the rules the launcher applies. Compiled by the
// split-KV small-T launcher (csrc/src/serve/ops/kernel/gqa_attention_decode.cuh,
// csrc/src/serve/ops/launcher/gqa_attention_decode_launch.cuh) and by the host check
// fork/native/tests/host/gqa_decode_partitions_check.cu.
//
// T95, SUROGATE_SERVE_GQA_FINE_PARTITIONS. The BF16/e4m3 small-T kernels split the keys into
// partitions anchored to absolute key positions; each partition is one CTA and the reducer merges
// them in key order. Upstream gives Hopper (cc 9.0) a fine table (128 keys up to 16K, 256 up to
// 64K, 2048 beyond) and every other device the default table (128 up to 4K, 512 up to 16K, 2048
// beyond). On a 170-SM RTX 5090 a 32K decode of Gemma 4 12B's global layers (512-wide heads, one KV
// head) is then 64 CTAs, and the last 8 each stream 4 MB of BF16 K/V alone: about 0.5 MB in flight
// against the ~1.25 MB that keeps the bus busy. The switch gives a cc 12.x device (sm_120, sm_121)
// another table:
//
//   unset or 0  upstream's choice (default table; Hopper keeps its fine table)
//   1           Hopper's fine table
//   long        Hopper's fine table up to 64K keys, 512-key partitions past it
//
// The table is a property of the device for the whole process: read once (the first attention plan
// or launch, at engine start, before any graph capture), so the workspace plan, every captured
// graph, the partial kernel and the reducer see the same partitions. The host passes the table to
// both kernels as an argument, which is what makes the device side agree with the host side on
// every architecture. Partitions stay anchored to absolute key positions, so a row's output does
// not depend on its batch, its width or the launch's split capacity: batch invariance holds by
// construction, as it does for upstream's two tables. Outputs differ from the default table's
// wherever a row sees keys at or past 4096 (other partitions, so another merge); below 4096 the
// tables agree and so do the bits.
//
// T96, SUROGATE_SERVE_GQA_DECODE_RING=1. The BF16 cache's key tiles are staged with cp.async and
// waited for at once, so a CTA's memory and its tensor cores take turns. The ring gives heads up to
// 256 wide a second K/V slot: the next tile is in flight while the current one is scored. It is
// taken only for a launch whose whole grid is co-resident with the ring's larger shared memory
// (one wave), so it never trades away resident CTAs; a wider grid keeps the plain kernel. The same
// bytes reach shared memory and the same arithmetic runs on them: bit-identical by construction.
// Not for e4m3 caches (their resident kernel already loads one tile ahead in registers), QSA
// selections, packed prompt lanes, or widths past two columns (decode and a one-draft verify; at
// three and four columns the 256-wide append kernels spilled 8 bytes a thread with the ring, ptxas
// sm_120a; where in the SASS was not recorded, and those instances are no longer built). Two columns
// can spill too: Gqa256_24q2's two-column append ring keeps 8 bytes on the stack (one STL, two LDL),
// all outside the key loop. That is an observation, not a rule; the two-column limit stays.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(__CUDACC__)
#define SUROGATE_FORK_GQA_PARTITIONS_HD __host__ __device__
#else
#define SUROGATE_FORK_GQA_PARTITIONS_HD
#endif

namespace surogate_fork::gqa_decode_partitions {

inline constexpr const char* kFineSwitch = "SUROGATE_SERVE_GQA_FINE_PARTITIONS";
inline constexpr const char* kRingSwitch = "SUROGATE_SERVE_GQA_DECODE_RING";

/// The partition tables the kernels know. The values travel as a kernel argument.
enum Table : int {
    kDefaultTable = 0,  // upstream's default: 128 to 4K, 512 to 16K, 2048 beyond
    kFineTable    = 1,  // upstream's Hopper table: 128 to 16K, 256 to 64K, 2048 beyond
    kLongTable    = 2,  // fork: kFineTable to 64K, 512 beyond
};

/// SUROGATE_SERVE_GQA_FINE_PARTITIONS: unset, "" or "0" is the default table, "1" the fine table,
/// "long" the long table. Anything else throws, naming the variable, so a typo is never a silent
/// default.
[[nodiscard]] inline int fine_switch_table(const char* raw) {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "0") == 0) { return kDefaultTable; }
    if (std::strcmp(raw, "1") == 0) { return kFineTable; }
    if (std::strcmp(raw, "long") == 0) { return kLongTable; }
    throw std::invalid_argument(std::string(kFineSwitch) + "=" + raw + ": expected 0, 1 or long");
}

/// The table a device of compute capability major.minor uses, given the switch's table. Hopper
/// keeps upstream's fine table whatever the switch says; only cc 12.x devices follow the switch.
[[nodiscard]] constexpr int device_table(int major, int minor, int switch_table) noexcept {
    if (major == 9 && minor == 0) { return kFineTable; }
    if (major == 12) { return switch_table; }
    return kDefaultTable;
}

/// The switch, read once per process.
[[nodiscard]] inline int fine_switch() {
    static const int table = fine_switch_table(std::getenv(kFineSwitch));
    return table;
}

/// The table's name in the log line.
[[nodiscard]] constexpr const char* table_name(int table) noexcept {
    return table == kFineTable ? "fine" : table == kLongTable ? "long" : "default";
}

/// One stderr line per device when the switch is set, naming the table that device got (the card's
/// experiments look for it to confirm the switch took effect). Called once per device by the host
/// gate in gqa_attention_decode.cuh.
inline void report_device_table(int device, int major, int minor, int table) {
    if (fine_switch() == kDefaultTable) { return; }
    std::fprintf(stderr, "gqa decode partitions (ledger T95): device %d cc %d.%d uses the %s table\n", device,
                 major, minor, table_name(table));
}

/// SUROGATE_SERVE_GQA_DECODE_RING: exactly "1" turns the ring on; unset, "" or "0" leaves it off;
/// anything else throws, naming the variable.
[[nodiscard]] inline bool ring_switch_value(const char* raw) {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "0") == 0) { return false; }
    if (std::strcmp(raw, "1") == 0) { return true; }
    throw std::invalid_argument(std::string(kRingSwitch) + "=" + raw + ": expected 0 or 1");
}

/// The ring switch, read once per process.
[[nodiscard]] inline bool ring_enabled() {
    static const bool enabled = [] {
        const bool on = ring_switch_value(std::getenv(kRingSwitch));
        if (on) { std::fprintf(stderr, "gqa decode ring (ledger T96): on\n"); }
        return on;
    }();
    return enabled;
}

/// A block's opt-in dynamic shared memory on sm_89 and sm_12x, the bound every tile here obeys.
inline constexpr int kMaxBlockSmem = 99 * 1024;

/// The widest launch (columns of one sequence) that has a ring variant.
inline constexpr int kRingMaxColumns = 2;

/// The second K/V slot: one 32-key tile of K and one of V, BF16.
[[nodiscard]] constexpr int ring_slot_bytes(int head_dim) noexcept { return 2 * 32 * head_dim * 2; }

/// Whether a kernel of `head_dim` and `smem_bytes` of shared memory has a ring variant: heads up
/// to 256 wide, a BF16 cache, a dense launch of at most two columns, and both slots inside a
/// block's shared memory.
[[nodiscard]] constexpr bool ring_capable(int head_dim, bool bf16_cache, bool sparse, int token_tile,
                                          bool lane_columns, int smem_bytes) noexcept {
    return head_dim <= 256 && bf16_cache && !sparse && !lane_columns && token_tile >= 1 &&
           token_tile <= kRingMaxColumns && smem_bytes + ring_slot_bytes(head_dim) <= kMaxBlockSmem;
}

/// The ring's schedule, which the partial kernel follows (gqa_attention_decode_bf16.cuh) and the
/// host check replays against the plain loop. Tile `kb` of a CTA's key loop is staged into slot
/// ring_slot(kb): tile 0 before the loop, tile kb + 1 at the top of iteration kb, which then scores
/// tile kb from ring_slot(kb). Tile kb + 1 so fills the slot tile kb - 1 was read from, released by
/// the barrier that ends iteration kb - 1, never the slot iteration kb reads.
/// The kernel calls it, and sinfer_ops compiles without --expt-relaxed-constexpr, hence the macro.
[[nodiscard]] SUROGATE_FORK_GQA_PARTITIONS_HD constexpr int ring_slot(int kb) noexcept { return kb & 1; }

/// The cp.async groups iteration `kb` of `key_blocks` may leave in flight when it waits for tile
/// kb: one (tile kb + 1's, issued just before the wait) when there is a next tile, none on the
/// last. The kernel tests the same thing as `kb + 1 < key_blocks` (that spelling compiles to the
/// instructions the ring had before this helper; fork/patches/tests/native pins the two together).
[[nodiscard]] constexpr int ring_outstanding(int kb, int key_blocks) noexcept {
    return kb + 1 < key_blocks ? 1 : 0;
}

/// Whether a launch of `grid_ctas` takes the ring: the switch is on and the device holds every CTA
/// of the ring kernel at once (`co_resident`, 0 when the query failed). A grid past one wave keeps
/// the plain kernel, which fits more CTAs on an SM.
[[nodiscard]] constexpr bool ring_takes(bool enabled, std::int64_t grid_ctas,
                                        std::int64_t co_resident) noexcept {
    return enabled && grid_ctas > 0 && co_resident > 0 && grid_ctas <= co_resident;
}

} // namespace surogate_fork::gqa_decode_partitions
