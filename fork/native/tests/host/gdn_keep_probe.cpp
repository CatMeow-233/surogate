// Fork-owned (ledger T133). Drives surogate_fork/gdn_keep.h (the switch, the slot layout, the route and the Keeper's
// bookkeeping) from fork/patches/tests/native/test_gdn_keep.py. Host only, no CUDA.
//
// usage: gdn_keep_probe layout B T H K V N recompute   -> JSON of the slot layout
//        gdn_keep_probe slot_bytes B T H K V N recompute -> {"slot_bytes"} (what T130's plan reserves; 0: refused)
//        gdn_keep_probe routes                        -> JSON of the route of every input combination
//        gdn_keep_probe switch <value|-> <margin|->    -> JSON {"on", "margin_mib"} or {"error"}
//        gdn_keep_probe keeper <allocations> [budget] -> reads commands from stdin, one answer line each:
//            begin L replay training eval cap recompute varlen   -> route (0 Off, 1 Record, 2 Restore, 3 KeptBack)
//            record L total cap                                  -> block id (allocated in order) or -1
//            done L total key                                    -> ok
//            lookup L total key cap                              -> block id or -1
//            poisoned                                            -> poisoned layer count
//            live                                                -> {"live_bytes", "live_blocks", "allocs", "freed",
//                                                                    "retired"}
//        <allocations> is how many blocks the allocator grants before it refuses (the margin); [budget] (bytes,
//        default unlimited) refuses an allocation that would take the live bytes above it (the free memory).
#include "surogate_fork/gdn_keep.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>

namespace gk = surogate_fork::gdn_keep;
namespace gv = surogate_fork::gdn_varlen;

static int layout(char** a) {
    long v[6];
    for (int i = 0; i < 6; ++i)
        v[i] = std::strtol(a[i], nullptr, 10);
    const bool recompute = std::strcmp(a[6], "1") == 0;
    gv::Geometry g;
    const std::string why = gv::try_geometry(v[0], v[1], v[2], v[3], v[4], static_cast<int>(v[5]), 1, 1, 1, 32, g);
    if (!why.empty()) {
        std::printf("{\"error\": \"%s\"}\n", why.c_str());
        return 1;
    }
    const gk::Layout l = gk::layout(g, recompute);
    std::printf("{\"o\": %zu, \"ht\": %zu, \"h\": %zu, \"vnew\": %zu, \"total\": %zu, \"ht_off\": %zu, \"h_off\": %zu, "
                "\"vnew_off\": %zu, \"slot_chunk_cap\": %d, \"nt_cap\": %d, \"bound_documents\": %d, "
                "\"stack_h_elems\": %ld}\n",
                l.o, l.ht, l.h, l.vnew, l.total(), l.ht_off(), l.h_off(), l.vnew_off(), gk::slot_chunk_cap(g),
                g.NT_cap, gv::bound_documents(), gv::buffer_spec(gv::Buf::H, g).elems);
    return 0;
}

static int slot_bytes(char** a) {
    long v[6];
    for (int i = 0; i < 6; ++i)
        v[i] = std::strtol(a[i], nullptr, 10);
    std::printf("{\"slot_bytes\": %zu}\n",
                gk::slot_bytes(v[0], v[1], v[2], v[3], v[4], static_cast<int>(v[5]), std::strcmp(a[6], "1") == 0));
    return 0;
}

static int routes() {
    std::printf("[");
    for (int m = 0; m < 128; ++m) {
        gk::RouteInputs in;
        in.on = m & 1, in.varlen = m & 2, in.lora = m & 4, in.recompute = m & 8, in.in_replay = m & 16;
        in.training_forward = m & 32, in.backward = m & 64;
        std::printf("%s[%d, %d]", m ? ", " : "", m, static_cast<int>(gk::route(in)));
    }
    std::printf("]\n");
    return 0;
}

static int switch_value(const char* on, const char* margin) {
    try {
        const gk::Switches s = gk::read_switches(std::strcmp(on, "-") ? on : nullptr,
                                                 std::strcmp(margin, "-") ? margin : nullptr);
        std::printf("{\"on\": %s, \"margin_mib\": %lld}\n", s.on ? "true" : "false", s.margin_mib);
    } catch (const std::invalid_argument& e) {
        std::printf("{\"error\": \"%s\"}\n", e.what());
    }
    return 0;
}

static int keeper(long grants, unsigned long long budget) {
    gk::Keeper k;
    std::unordered_map<void*, int> ids;
    std::unordered_map<void*, std::size_t> live;  // block -> bytes, what the device holds
    unsigned long long live_bytes = 0;
    int next = 0, allocs = 0, freed = 0;
    std::string line;
    auto id_of = [&](const void* p) { return p ? ids.at(const_cast<void*>(p)) : -1; };
    while (std::getline(std::cin, line)) {
        std::istringstream is(line);
        std::string cmd;
        is >> cmd;
        if (cmd == "begin") {
            int L, replay, training, eval, cap, recompute, varlen;
            is >> L >> replay >> training >> eval >> cap >> recompute >> varlen;
            gk::RouteInputs in;
            in.on = true, in.lora = true, in.varlen = varlen, in.recompute = recompute, in.in_replay = replay;
            in.training_forward = training;
            std::cout << static_cast<int>(k.forward_begin(L, in, eval, cap)) << std::endl;
        } else if (cmd == "record") {
            int L, cap;
            std::size_t total;
            is >> L >> total >> cap;
            auto* s = k.record_slot(
                L, total, cap,
                [&](std::size_t want) -> void* {
                    if (grants <= 0 || live_bytes + want > budget) return nullptr;
                    --grants;
                    void* p = std::malloc(1);
                    ids[p] = next++;
                    live[p] = want;
                    live_bytes += want;
                    ++allocs;
                    return p;
                },
                [&](void* old) {
                    live_bytes -= live.at(old);
                    live.erase(old);
                    ++freed;  // the id stays reserved: a block is never reused under the same id
                });
            std::cout << (s ? id_of(s->att) : -1) << std::endl;
        } else if (cmd == "done") {
            int L, key;
            std::size_t total;
            is >> L >> total >> key;
            k.record_done(L, total, gk::Key{1, key, 1, 1, 1, 1, true});
            std::cout << "ok" << std::endl;
        } else if (cmd == "lookup") {
            int L, key, cap;
            std::size_t total;
            is >> L >> total >> key >> cap;
            const auto* s = k.lookup(L, total, gk::Key{1, key, 1, 1, 1, 1, true}, cap);
            std::cout << (s ? id_of(s->att) : -1) << std::endl;
        } else if (cmd == "live") {
            std::cout << "{\"live_bytes\": " << live_bytes << ", \"live_blocks\": " << live.size()
                      << ", \"allocs\": " << allocs << ", \"freed\": " << freed
                      << ", \"retired\": " << k.book.retired().size() << "}" << std::endl;
        } else if (cmd == "poisoned") {
            std::cout << k.book.poisoned_layers() << std::endl;
        } else {
            std::cout << "error" << std::endl;
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 9 && std::strcmp(argv[1], "layout") == 0) return layout(argv + 2);
    if (argc == 9 && std::strcmp(argv[1], "slot_bytes") == 0) return slot_bytes(argv + 2);
    if (argc == 2 && std::strcmp(argv[1], "routes") == 0) return routes();
    if (argc == 4 && std::strcmp(argv[1], "switch") == 0) return switch_value(argv[2], argv[3]);
    if ((argc == 3 || argc == 4) && std::strcmp(argv[1], "keeper") == 0)
        return keeper(std::strtol(argv[2], nullptr, 10),
                      argc == 4 ? std::strtoull(argv[3], nullptr, 10) : ~0ULL);
    std::fprintf(stderr, "usage: see the header comment\n");
    return 2;
}
