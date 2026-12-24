// Fork-owned (ledger T136). Ordinary decode graph executables kept for at most K batch sizes.
//
// An engine without a draft head captures one ordinary and one chained decode graph definition
// per (batch size b, frontier profile) and, upstream, instantiates and uploads one executable per
// (b, topology class) of each family at startup (program_impl.h, prepare_graphs and
// instantiate_graph_family). The definitions (cudaGraph_t) are host objects; the executables hold
// the device memory, and build_sequence_plan (layouts_impl.h) books it as
// ordinary_graph_allowance_per_lane_bytes x decode_batch_capacity (x 2 with base rounds), 12 MiB a
// lane on qwen3_5: 1.5 GiB at 128 lanes, which an automatic KV capacity gives up for the engine's
// lifetime.
//
// SUROGATE_FORK_SERVE_GRAPH_LRU=K (an integer in [1, 4096], read once per process, printed once)
// keeps every definition but executables for at most K batch sizes per round flavor, chosen by
// least recent use. One entry is a batch size b and covers every topology class of b in both the
// ordinary and the chained family of that flavor, so the per-lane bound (which covers both
// families) still bounds an entry. The plan books per_lane x min(K, batch capacity) x flavors.
// The switch acts only where that is less than upstream's booking (K below the decode batch
// capacity of an engine without a draft head, lowers()); elsewhere nothing changes.
// SUROGATE_FORK_SERVE_GRAPH_LRU_TRACE=1 (unset: off; any other value throws) prints one line per
// executable a round instantiates, timed with the stream synchronized before and after, so the
// figure includes the upload's device time (and the trace perturbs the rounds it times).
//
// Startup (qualify) mirrors instantiate_graph_family's qualification for every definition --
// instantiate the class's first profile, upload, launch it once on its representative state,
// patch in and upload every other profile of the class, reinstall the first -- but admits each
// b into the LRU before instantiating it, so no more than K entries ever hold executables. fill()
// then instantiates every class of both families for the K entries left (the K largest batch
// sizes), so the startup footprint check in prepare_graphs measures K full entries against the
// K-entry allowance. A round (admit, then ensure for the ordinary and, with a burst, the chained
// profile) makes its b the most recent entry, releases the executables of entries evicted by it
// in both families, and instantiates and uploads, on the launch stream before the first launch,
// any executable of b that is not resident. Eviction happens before instantiation, so a miss
// takes the memory its victim gave back. If instantiation or upload still fails (an executable
// larger than its victim), ensure releases further entries, least recent first, of the same flavor
// and then of the other, and retries; only when nothing else is left does the error reach the
// round, as upstream's own rebuild on a profile switch does.
//
// Outputs: each b keeps its own captured definition and an executable instantiated from it is the
// same program, so rounds are bit-identical to upstream's (upstream already re-instantiates from
// the definition on every profile switch, install_graph_profile). What changes is time (a miss
// instantiates and uploads before its round) and the KV capacity an automatic plan resolves to.
// Not measured on any GPU.
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace surogate_fork::graph_lru {

inline constexpr const char* kSwitch        = "SUROGATE_FORK_SERVE_GRAPH_LRU";
inline constexpr const char* kTraceSwitch   = "SUROGATE_FORK_SERVE_GRAPH_LRU_TRACE";
inline constexpr std::uint32_t kMaximum     = 4096;

struct Setting {
    bool enabled          = false;
    std::uint32_t entries = 0;
    bool trace            = false;
};

/// The switch's value. nullptr is upstream; anything but a decimal integer in [1, kMaximum] throws,
/// naming the switch.
inline Setting parse(const char* raw) {
    if (raw == nullptr) { return {}; }
    const std::string text(raw);
    bool digits = !text.empty() && text.size() <= 4;
    for (const char c : text) { digits = digits && c >= '0' && c <= '9'; }
    const unsigned long value = digits ? std::strtoul(text.c_str(), nullptr, 10) : 0UL;
    if (!digits || value < 1 || value > kMaximum) {
        throw std::invalid_argument(std::string(kSwitch) + "='" + text +
                                    "': expected the number of batch sizes as an integer in [1, 4096]");
    }
    return Setting{true, static_cast<std::uint32_t>(value)};
}

/// The trace switch's value: nullptr is off, "1" is on, anything else throws, naming the switch.
inline bool parse_trace(const char* raw) {
    if (raw == nullptr) { return false; }
    if (std::string(raw) == "1") { return true; }
    throw std::invalid_argument(std::string(kTraceSwitch) + "='" + raw + "': expected 1 or unset");
}

inline const Setting& setting() {
    static const Setting value = [] {
        Setting parsed = parse(std::getenv(kSwitch));
        parsed.trace   = parse_trace(std::getenv(kTraceSwitch));
        if (parsed.enabled) {
            std::fprintf(stderr,
                         "%s=%u: ordinary decode graph executables kept for at most %u batch sizes "
                         "per round flavor, the rest instantiated on first use (engines without a "
                         "draft head whose decode batch capacity is larger)%s\n",
                         kSwitch, parsed.entries, parsed.entries,
                         parsed.trace ? "; trace on: one line per instantiation, the stream "
                                        "synchronized before and after each"
                                      : "");
            std::fflush(stderr);
        }
        return parsed;
    }();
    return value;
}

/// Whether the switch lowers the booking of an engine without a draft head whose decode batch
/// capacity is `batch_capacity`.
inline bool lowers(std::uint32_t batch_capacity) {
    const Setting& s = setting();
    return s.enabled && s.entries < batch_capacity;
}

/// The batch sizes the ordinary graph allowance books: `batch_capacity` upstream, min(K, capacity)
/// with the switch.
inline std::uint32_t booked_batches(std::uint32_t batch_capacity) {
    return lowers(batch_capacity) ? setting().entries : batch_capacity;
}

/// Whether an excess the driver cannot attribute to this process refuses the startup: only an
/// engine whose allowance the switch lowered (upstream warns and continues).
inline bool refuse_unattributed(bool ordinary_plan, std::uint32_t batch_capacity) {
    return ordinary_plan && lowers(batch_capacity);
}

/// Appended to the allowance refusal of a plan the switch lowered; empty otherwise.
inline std::string refusal_note(bool ordinary_plan, std::uint32_t batch_capacity) {
    if (!refuse_unattributed(ordinary_plan, batch_capacity)) { return {}; }
    return std::string(" (") + kSwitch + "=" + std::to_string(setting().entries) +
           " booked that many batch sizes of the " + std::to_string(batch_capacity) +
           "; raise it or unset it)";
}

/// Least-recently-used batch sizes, most recent last. At most a few hundred entries, so linear
/// scans are cheaper than any node structure.
class Residency {
public:
    void configure(std::uint32_t capacity) {
        capacity_ = capacity;
        order_.clear();
        order_.reserve(capacity + 1U);
    }
    [[nodiscard]] std::uint32_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] const std::vector<std::uint32_t>& order() const noexcept { return order_; }
    [[nodiscard]] bool contains(std::uint32_t b) const noexcept {
        for (const std::uint32_t entry : order_) {
            if (entry == b) { return true; }
        }
        return false;
    }

    /// Makes `b` the most recent entry; returns the entries evicted so that at most capacity remain.
    std::vector<std::uint32_t> touch(std::uint32_t b) {
        for (std::size_t i = 0; i < order_.size(); ++i) {
            if (order_[i] == b) {
                order_.erase(order_.begin() + static_cast<std::ptrdiff_t>(i));
                break;
            }
        }
        order_.push_back(b);
        std::vector<std::uint32_t> evicted;
        while (order_.size() > capacity_) {
            evicted.push_back(order_.front());
            order_.erase(order_.begin());
        }
        return evicted;
    }

    /// Removes and returns the least recent entry other than `keep`, if there is one.
    std::optional<std::uint32_t> evict_other(std::optional<std::uint32_t> keep) {
        for (std::size_t i = 0; i < order_.size(); ++i) {
            if (keep && order_[i] == *keep) { continue; }
            const std::uint32_t b = order_[i];
            order_.erase(order_.begin() + static_cast<std::ptrdiff_t>(i));
            return b;
        }
        return std::nullopt;
    }

private:
    std::uint32_t capacity_ = 0;
    std::vector<std::uint32_t> order_;
};

/// Releases every executable of batch size `b` in `family` (profiles carry the batch size,
/// topologies the class the profiles name).
template <class Family>
std::size_t release(Family& family, std::uint32_t b) {
    std::size_t released = 0;
    for (const auto& profile : family.profiles) {
        if (profile.batch_size != b) { continue; }
        for (auto& topology : family.topologies) {
            if (topology.topology_class == profile.topology_class && topology.executable.ready()) {
                topology.executable.reset();
                topology.installed_profile.reset();
                ++released;
            }
        }
    }
    return released;
}

template <class Family>
auto& topology_of(Family& family, std::uint32_t topology_class) {
    for (auto& topology : family.topologies) {
        if (topology.topology_class == topology_class) { return topology; }
    }
    throw std::logic_error("ordinary CUDA Graph topology is unavailable");
}

/// The LRU over the ordinary and chained families of each round flavor (0: rounds, 1: base rounds).
template <class Family>
class Cache {
public:
    [[nodiscard]] bool enabled() const noexcept { return entries_ != 0; }
    [[nodiscard]] std::uint32_t entries() const noexcept { return entries_; }
    /// Executables instantiated by rounds (each class of each family counts).
    [[nodiscard]] std::uint64_t misses() const noexcept { return misses_; }
    /// Rounds whose batch size was not resident when admitted (what the simulation counts).
    [[nodiscard]] std::uint64_t entry_misses() const noexcept { return entry_misses_; }
    [[nodiscard]] std::uint64_t evictions() const noexcept { return evictions_; }
    [[nodiscard]] std::uint64_t retries() const noexcept { return retries_; }
    [[nodiscard]] const Residency& residency(std::size_t flavor) const { return residency_.at(flavor); }

    /// Turns the cache on with `entries` batch sizes per flavor over the four families; 0 leaves it
    /// off. The families must outlive the cache's use.
    void configure(std::uint32_t entries, std::array<Family*, 2> ordinary, std::array<Family*, 2> chained) {
        entries_  = entries;
        ordinary_ = ordinary;
        chained_  = chained;
        for (Residency& residency : residency_) { residency.configure(entries); }
        trace_ = setting().trace;
    }

    /// A round's admission: makes `b` the most recent entry of `flavor`, releasing the executables of
    /// what it evicts, and counts an entry miss when `b` was not resident.
    void admit(std::size_t flavor, std::uint32_t b) {
        entry_new_ = !residency_.at(flavor).contains(b);
        if (entry_new_) { ++entry_misses_; }
        enter(flavor, b);
    }

    /// Instantiates and uploads, on `stream`, the executable of `profile`'s topology in `family`
    /// unless it is resident. On failure, releases further entries and retries (see the header).
    /// `synchronize()` waits for the stream; only the trace calls it, before the clock starts (so
    /// earlier rounds' work is not counted) and after the upload (cudaGraphUpload only enqueues), so
    /// the printed time is host instantiation plus the upload's device time.
    template <class Profile, class Stream, class Synchronize>
    void ensure(std::size_t flavor, Family& family, Profile& profile, Stream stream, Synchronize&& synchronize) {
        auto& topology = topology_of(family, profile.topology_class);
        if (topology.executable.ready()) { return; }
        if (trace_) { synchronize(); }
        const auto start = std::chrono::steady_clock::now();
        for (;;) {
            try {
                topology.executable.instantiate(profile.definition);
                topology.executable.upload(stream);
                break;
            } catch (const std::runtime_error&) {
                topology.executable.reset();
                if (!make_room(flavor, profile.batch_size)) { throw; }
                ++retries_;
            }
        }
        topology.installed_profile = static_cast<std::size_t>(&profile - family.profiles.data());
        ++misses_;
        if (trace_) {
            synchronize();
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            // entry=new: the round's batch size was not resident when admitted (an LRU entry miss, the
            // unit of the simulation); entry=held: a resident entry instantiating another topology class.
            std::fprintf(stderr,
                         "graph-lru: miss flavor=%zu b=%u class=%u family=%s entry=%s %.2f ms "
                         "(entry misses %llu, instantiations %llu, evictions %llu)\n",
                         flavor, profile.batch_size, profile.topology_class,
                         &family == ordinary_[flavor] ? "ordinary" : "chained", entry_new_ ? "new" : "held", ms,
                         static_cast<unsigned long long>(entry_misses_), static_cast<unsigned long long>(misses_),
                         static_cast<unsigned long long>(evictions_));
        }
    }

    /// instantiate_graph_family's qualification of every definition, admitting each batch size
    /// before it is instantiated so that at most `entries` hold executables. `prepare(frontier, b)`
    /// stages the representative state; `synchronize()` waits for the stream.
    template <class Stream, class Prepare, class Synchronize>
    void qualify(std::size_t flavor, Family& family, const char* label, Stream stream, Prepare&& prepare,
                 Synchronize&& synchronize) {
        if (family.profiles.empty()) {
            throw std::logic_error(std::string(label) + " CUDA Graph family has no profiles");
        }
        for (const auto& profile : family.profiles) {
            if (!profile.definition.ready()) {
                throw std::logic_error(std::string(label) + " CUDA Graph definition is empty");
            }
            bool known = false;
            for (const auto& topology : family.topologies) {
                known = known || topology.topology_class == profile.topology_class;
            }
            if (known) { continue; }
            family.topologies.emplace_back();
            family.topologies.back().topology_class = profile.topology_class;
        }
        for (auto& topology : family.topologies) {
            std::optional<std::size_t> first;
            for (std::size_t i = 0; i < family.profiles.size(); ++i) {
                auto& profile = family.profiles[i];
                if (profile.topology_class != topology.topology_class) { continue; }
                if (!first) {
                    first = i;
                    enter(flavor, profile.batch_size);
                    topology.executable.instantiate(profile.definition);
                    topology.installed_profile = i;
                    topology.executable.upload(stream);
                    synchronize();
                    prepare(profile.min_execution_frontier, profile.batch_size);
                    synchronize();
                    topology.executable.launch(stream);
                    synchronize();
                    continue;
                }
                install_and_upload(topology, family, i, stream, synchronize);
            }
            if (!first) {
                throw std::logic_error(std::string(label) + " CUDA Graph topology has no definitions");
            }
            if (topology.installed_profile != *first) {
                install_and_upload(topology, family, *first, stream, synchronize);
            }
        }
    }

    /// After every family is qualified: instantiates every topology of both families for each
    /// resident entry, so the startup footprint holds `entries` full entries per flavor.
    template <class Stream, class Synchronize>
    void fill(Stream stream, Synchronize&& synchronize) {
        for (std::size_t flavor = 0; flavor < residency_.size(); ++flavor) {
            for (const std::uint32_t b : residency_[flavor].order()) {
                for (Family* family : {ordinary_[flavor], chained_[flavor]}) {
                    if (family == nullptr) { continue; }
                    // The first profile of each class of b, as qualify leaves a class installed.
                    for (auto& profile : family->profiles) {
                        if (profile.batch_size != b) { continue; }
                        auto& topology = topology_of(*family, profile.topology_class);
                        if (topology.executable.ready()) { continue; }
                        topology.executable.instantiate(profile.definition);
                        topology.installed_profile = static_cast<std::size_t>(&profile - family->profiles.data());
                        topology.executable.upload(stream);
                    }
                }
            }
        }
        synchronize();
    }

private:
    template <class Topology, class Stream, class Synchronize>
    static void install_and_upload(Topology& topology, Family& family, std::size_t index, Stream stream,
                                   Synchronize& synchronize) {
        if (topology.installed_profile != index) {
            topology.executable.update(family.profiles[index].definition);
            topology.installed_profile = index;
        }
        topology.executable.upload(stream);
        synchronize();
    }

    /// Admission without the round's accounting (startup).
    void enter(std::size_t flavor, std::uint32_t b) {
        for (const std::uint32_t evicted : residency_.at(flavor).touch(b)) { drop(flavor, evicted); }
    }

    void drop(std::size_t flavor, std::uint32_t b) {
        if (ordinary_[flavor] != nullptr) { release(*ordinary_[flavor], b); }
        if (chained_[flavor] != nullptr) { release(*chained_[flavor], b); }
        ++evictions_;
    }

    bool make_room(std::size_t flavor, std::uint32_t keep) {
        if (const auto victim = residency_.at(flavor).evict_other(keep)) {
            drop(flavor, *victim);
            return true;
        }
        const std::size_t other = 1 - flavor;
        if (const auto victim = residency_.at(other).evict_other(std::nullopt)) {
            drop(other, *victim);
            return true;
        }
        return false;
    }

    std::uint32_t entries_ = 0;
    std::array<Family*, 2> ordinary_{};
    std::array<Family*, 2> chained_{};
    std::array<Residency, 2> residency_{};
    std::uint64_t misses_    = 0;
    std::uint64_t evictions_ = 0;
    std::uint64_t retries_   = 0;
    std::uint64_t entry_misses_ = 0;
    bool entry_new_          = false;
    bool trace_              = false;
};

} // namespace surogate_fork::graph_lru
