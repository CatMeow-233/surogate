// Ledger T145: the switch of the one-token NVFP4 GEMV dependent launches, its log line and the launch
// counters (surogate_fork/nvfp4_decode_pdl.h). The twins themselves are templates in
// surogate_fork/nvfp4_decode_pdl.cuh, instantiated by the upstream files that launch the kernels.

#include "surogate_fork/nvfp4_decode_pdl.h"

#include "surogate_fork/decode_pdl.h"

#include "core/pdl.cuh"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace surogate_fork::nvfp4_decode_pdl {
namespace {

thread_local LaunchCounts counts;

Mode read_mode() {
    const char* raw = std::getenv(kSwitch);
    Mode requested  = Mode::Off;
    if (!parse_mode(raw, requested)) {
        throw std::invalid_argument(std::string(kSwitch) + "=" + raw +
                                    ": expected 0 (off), 1 (dependent launch) or 2 (dependent launch with "
                                    "the weight codes prefetched to L2 before the wait)");
    }
    if (requested == Mode::Off) { return Mode::Off; }
    if (!sinfer::pdl::pdl_supported()) {
        std::fprintf(stderr,
                     "[fork T145] %s=%s ignored: programmatic dependent launch is unavailable "
                     "(SUROGATE_SERVE_NO_PDL set, or a device below sm_90); the NVFP4 GEMVs launch plainly\n",
                     kSwitch, raw);
        return Mode::Off;
    }
    std::fprintf(stderr,
                 "[fork T145] one-token NVFP4 GEMVs launch as programmatic dependents (%s=%s: %s); T89's norm "
                 "twins are %s\n",
                 kSwitch, raw,
                 requested == Mode::Prefetch ? "weight codes prefetched to L2 before the wait" : "wait first",
                 decode_pdl::enabled() ? "on" : "off (SUROGATE_FORK_SERVE_DECODE_PDL unset): the GEMVs' norm "
                                                "predecessors launch plainly, little to hide");
    return requested;
}

} // namespace

Mode mode() {
    static const Mode selected = read_mode();
    return selected;
}

void count(Kind kind, Mode selected) noexcept {
    if (selected == Mode::Off) { return; }
    ++counts.by_kind[static_cast<int>(kind)][selected == Mode::Prefetch ? 1 : 0];
}

LaunchCounts launch_counts() noexcept { return counts; }

} // namespace surogate_fork::nvfp4_decode_pdl
