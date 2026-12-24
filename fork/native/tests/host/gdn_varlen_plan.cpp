// Fork-owned (ledger T102; the backward_kept plan is T133's). Prints the varlen gated delta rule plan of
// surogate_fork/gdn_varlen.h as JSON, so fork/patches/tests/native/test_gdn_varlen.py can run the exact
// launches the executor issues (in the Triton interpreter) and check its buffer sizes. Host only, no CUDA.
//
// usage: gdn_varlen_plan B T H K V N BV_h BV_o BV_dhu BK_bwd scale
//        gdn_varlen_plan route B T H K V N BV_h BV_o BV_dhu BK_bwd backward free_stack_bytes capturing
#include "surogate_fork/gdn_varlen.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace gv = surogate_fork::gdn_varlen;

static void print_plan(const char* key, const std::vector<gv::Step>& plan) {
    std::printf("\"%s\": [", key);
    for (std::size_t i = 0; i < plan.size(); ++i) {
        const auto& s = plan[i];
        static const char* kinds[] = {"launch", "memset", "copy", "axpy"};
        std::printf(
            "%s\n  {\"kind\": \"%s\", \"kernel\": \"%s\", \"grid\": [%u, %u, %u], \"dst\": \"%s\", \"src\": \"%s\", "
            "\"dst_off\": %ld, \"src_off\": %ld, \"count\": %ld, \"args\": [",
            i ? "," : "",
            kinds[static_cast<int>(s.kind)],
            s.kernel.c_str(),
            s.grid[0],
            s.grid[1],
            s.grid[2],
            s.dst == gv::Buf::Count ? "" : gv::buf_name(s.dst),
            s.src == gv::Buf::Count ? "" : gv::buf_name(s.src),
            s.dst_off,
            s.src_off,
            s.count);
        for (std::size_t j = 0; j < s.args.size(); ++j) {
            const auto& a = s.args[j];
            if (a.kind == gv::Arg::Kind::Ptr)
                std::printf("%s[\"ptr\", \"%s\", %ld]", j ? ", " : "", gv::buf_name(a.buf), a.offset);
            else if (a.kind == gv::Arg::Kind::I32)
                std::printf("%s[\"i32\", %d]", j ? ", " : "", a.i);
            else
                std::printf("%s[\"f32\", %.9g]", j ? ", " : "", a.f);
        }
        std::printf("]}");
    }
    std::printf("]");
}

// The executor's route for one call (gv::decide): {"route": "varlen" | "upstream" | "refuse", "reason": ...}.
static int print_route(char** argv) {
    long v[13];
    for (int i = 0; i < 13; ++i)
        v[i] = std::strtol(argv[i + 2], nullptr, 10);
    gv::Geometry g;
    const auto d = gv::decide(v[0],
                              v[1],
                              v[2],
                              v[3],
                              v[4],
                              static_cast<int>(v[5]),
                              static_cast<int>(v[6]),
                              static_cast<int>(v[7]),
                              static_cast<int>(v[8]),
                              static_cast<int>(v[9]),
                              v[10] != 0,
                              v[11],
                              v[12] != 0,
                              g);
    static const char* routes[] = {"varlen", "upstream", "refuse"};
    std::printf("{\"route\": \"%s\", \"reason\": \"%s\"}\n", routes[static_cast<int>(d.route)], d.reason.c_str());
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 15 && std::strcmp(argv[1], "route") == 0) return print_route(argv);
    if (argc != 12) {
        std::fprintf(stderr, "usage: %s B T H K V N BV_h BV_o BV_dhu BK_bwd scale\n", argv[0]);
        return 2;
    }
    long v[10];
    for (int i = 0; i < 10; ++i)
        v[i] = std::strtol(argv[i + 1], nullptr, 10);
    const float scale = std::strtof(argv[11], nullptr);
    try {
        const auto g = gv::make_geometry(v[0],
                                         v[1],
                                         v[2],
                                         v[3],
                                         v[4],
                                         static_cast<int>(v[5]),
                                         static_cast<int>(v[6]),
                                         static_cast<int>(v[7]),
                                         static_cast<int>(v[8]),
                                         static_cast<int>(v[9]));
        std::printf("{\"NT_cap\": %d, \"NK\": %d, \"tokens\": %ld, \"enabled\": %s, \"buffers\": {",
                    g.NT_cap,
                    g.NK,
                    g.tokens,
                    gv::enabled() ? "true" : "false");
        for (int b = 0; b < static_cast<int>(gv::Buf::Count); ++b) {
            const auto spec = gv::buffer_spec(static_cast<gv::Buf>(b), g);
            std::printf("%s\"%s\": [%ld, %d]",
                        b ? ", " : "",
                        gv::buf_name(static_cast<gv::Buf>(b)),
                        spec.elems,
                        spec.bytes);
        }
        std::printf("},\n\"stack_forward\": %ld, \"stack_backward\": %ld, \"stack_over_whole_row\": %ld, "
                    "\"bound_documents\": %d,",
                    gv::stack_bytes(g, false),
                    gv::stack_bytes(g, true),
                    gv::stack_bytes_over_whole_row(g.B, g.T, g.H, g.K, g.V, g.N),
                    gv::bound_documents());
        std::printf("\n\"per_document_forward\": %ld, \"per_document_backward_per_doc\": %ld,\n",
                    gv::per_document_ops(1, g.NK, false),
                    gv::per_document_ops(1, g.NK, true) - 2);
        print_plan("forward", gv::plan_forward(g, scale));
        std::printf(",\n");
        print_plan("backward", gv::plan_backward(g, scale));
        std::printf(",\n");
        print_plan("backward_kept", gv::plan_backward(g, scale, true));  // T133: H/VNew kept from the forward
        std::printf("}\n");
    } catch (const std::exception& e) {
        std::printf("{\"error\": \"%s\"}\n", e.what());
        return 1;
    }
    return 0;
}
