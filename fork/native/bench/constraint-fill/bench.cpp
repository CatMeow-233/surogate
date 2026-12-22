// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Host time of the grammar-mask work of one decode round (ledger T43), upstream's serial loop against the fork's fill
// pool, on the engine's own grammar code: csrc/src/serve/runtime/contract/constraint.cpp (llguidance for JSON schemas,
// xgrammar for tool-call structural tags) over a real tokenizer vocabulary. No GPU: the pageable and pinned copies
// are not part of this measurement.
//
// Each row is one request with its own grammar state and its own argument document (four tool schemas, values varied
// per row). Its trajectory is the document tokenized under the grammar (the longest vocabulary token the mask allows
// at each step, then a stop token), computed once, so that every arm replays exactly the same accepts. A round is, for
// every row: accept the row's next token, then fill its bitmask. The serial arm does that row after row on one thread,
// as ProgramImplCore::update_constraint does; a pool arm runs the rows on surogate_fork::constraint::RowFillPool with
// the given thread count, as ConstraintMaskStage::stage does. A second serial arm, serial_control, does exactly the
// serial arm's work: it is the null control, and its ratio to the serial arm is the noise floor of the measurement.
//
// The arms are interleaved round by round: in each pass every arm starts from fresh states advanced by the same
// warm-up tokens, and each round runs every arm once, in an order that rotates with the round and the pass, so that a
// change of host load hits all arms alike. A pool arm's ratio is taken per round against the serial arm's time for
// the same round of the same pass; the report gives the median and the 10th and 90th percentiles of those ratios.
// A (grammar, rows) result counts only when the null control's median ratio is within 10% of 1 (verdict VALID);
// otherwise the verdict is NOISY and the pool ratios of that line say nothing. The bitmasks of every round of every
// arm are compared with the serial arm's.
//
// The JSON compiler gets an encode callback, as the frontend gives it the model tokenizer's encode
// (Frontend::compile_json_constraint): llguidance then tokenizes through it instead of its approximate greedy
// tokenizer. Here it is a greedy longest-match over the vocabulary's byte strings, not the model's BPE merges: it
// round-trips byte for byte, which is what llguidance requires of it, but its tokenizations can differ from the
// model's. Its calls are counted, and those made on threads other than the main thread show that the callback runs
// concurrently on the pool threads.
//
// usage: bench VOCAB_FILE [rows,...] [threads,...] [rounds] [warmup] [passes] [encode]
//   VOCAB_FILE  written by vocab_dump.py
//   defaults: rows 16,32,64; threads 1,2,4; every round of the shortest trajectory; warmup 0 (tokens accepted
//   before timing starts); passes 5; encode "greedy" ("none": no callback, llguidance's approximate tokenizer)
// Output: per (grammar, rows) one line per arm (median and 90th percentile of the round time; for the other arms the
// paired ratio to the serial arm), an encode-callback line and a verdict line; then "MASKS identical" or
// "MASKS DIFFER".

#include "runtime/contract/constraint.h"
#include "surogate_fork/constraint_fill.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <iterator>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

using sinfer::CompiledTokenConstraint;
using sinfer::TokenConstraintState;
using sinfer::TokenId;

namespace {

struct Vocab {
    std::vector<std::string> tokens;
    std::vector<TokenId> stops;
};

Vocab load_vocab(const char* path) {
    std::ifstream in(path, std::ios::binary);
    char magic[4];
    std::uint32_t n = 0, s = 0;
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(&n), 4);
    in.read(reinterpret_cast<char*>(&s), 4);
    if (!in || std::memcmp(magic, "SVOC", 4) != 0) {
        throw std::runtime_error("not a vocab_dump.py file");
    }
    Vocab v;
    v.stops.resize(s);
    for (auto& stop : v.stops) {
        std::uint32_t id = 0;
        in.read(reinterpret_cast<char*>(&id), 4);
        stop = static_cast<TokenId>(id);
    }
    v.tokens.resize(n);
    for (auto& token : v.tokens) {
        std::uint32_t len = 0;
        in.read(reinterpret_cast<char*>(&len), 4);
        token.resize(len);
        in.read(token.data(), len);
    }
    if (!in) {
        throw std::runtime_error("truncated vocab file");
    }
    return v;
}

std::vector<std::uint32_t> parse_list(const char* text) {
    std::vector<std::uint32_t> out;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        out.push_back(static_cast<std::uint32_t>(std::stoul(item)));
    }
    return out;
}

// Tool-argument schemas of the shape agent workloads send: nested objects, arrays, enums, numbers and free strings.
const char* const kSchemas[] = {
    R"({"type":"object","properties":{"location":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]},"days":{"type":"integer","minimum":1,"maximum":14}},"required":["location","unit","days"],"additionalProperties":false})",
    R"({"type":"object","properties":{"query":{"type":"string"},"filters":{"type":"array","items":{"type":"object","properties":{"field":{"type":"string"},"op":{"type":"string","enum":["eq","ne","lt","gt","contains"]},"value":{"type":"string"}},"required":["field","op","value"],"additionalProperties":false}},"limit":{"type":"integer"}},"required":["query","filters","limit"],"additionalProperties":false})",
    R"({"type":"object","properties":{"title":{"type":"string"},"priority":{"type":"string","enum":["low","medium","high","urgent"]},"assignees":{"type":"array","items":{"type":"string"}},"estimate_hours":{"type":"number"},"labels":{"type":"array","items":{"type":"string","enum":["bug","feature","docs","perf","security"]}}},"required":["title","priority","assignees","estimate_hours","labels"],"additionalProperties":false})",
    R"({"type":"object","properties":{"path":{"type":"string"},"edits":{"type":"array","items":{"type":"object","properties":{"line":{"type":"integer"},"old":{"type":"string"},"new":{"type":"string"}},"required":["line","old","new"],"additionalProperties":false}},"dry_run":{"type":"boolean"}},"required":["path","edits","dry_run"],"additionalProperties":false})",
};

std::string tool_tag(const std::string& schema, const std::string& name) {
    // The shape csrc/src/serve/serve/tool_constraints.cpp builds for a required call in the Qwen/Hermes JSON format.
    return std::string(
               R"({"type":"structural_tag","format":{"type":"tags_with_separator","tags":[{"type":"tag","begin":"<tool_call>\n{\"name\": \")") +
           name + R"(\", \"arguments\": ","content":{"type":"json_schema","json_schema":)" + schema +
           R"(,"style":"json","any_order":false,"max_whitespace_cnt":1},"end":"}\n</tool_call>"}],"separator":"\n","at_least_one":true,"stop_after_first":true}})";
}

bool allowed(const std::vector<std::int32_t>& mask, int token) {
    return (static_cast<std::uint32_t>(mask[token / 32]) >> (token % 32)) & 1u;
}

// The argument document row `row` sends for schema `schema`: the shape of kSchemas[schema], values varied per row so
// that no two rows walk the same grammar states. `sorted_keys`: object keys in alphabetical order, the order the JSON
// route enforces (JsonConstraintCompiler::compile re-serialises the schema through nlohmann::json, whose objects
// keep their keys sorted, and llguidance emits properties in schema order); the tool route keeps the declared order.
std::string document(std::size_t schema, std::uint32_t row, bool sorted_keys) {
    const std::string n = std::to_string(row);
    switch (schema) {
        case 0: {
            const std::string location = R"("location":"San Francisco, CA )" + n + R"(")";
            const std::string unit = std::string(R"("unit":")") + (row % 2 ? "celsius" : "fahrenheit") + R"(")";
            const std::string days = R"("days":)" + std::to_string(1 + row % 14);
            return sorted_keys ? "{" + days + "," + location + "," + unit + "}"
                               : "{" + location + "," + unit + "," + days + "}";
        }
        case 1: {
            const std::string query = R"("query":"open issues about memory leaks in module )" + n + R"(")";
            const std::string filters =
                sorted_keys
                    ? R"("filters":[{"field":"state","op":"eq","value":"open"},{"field":"label","op":"contains","value":"mem)" +
                          n + R"("}])"
                    : R"("filters":[{"field":"state","op":"eq","value":"open"},{"field":"label","op":"contains","value":"mem)" +
                          n + R"("}])";
            const std::string limit = R"("limit":)" + std::to_string(10 + row);
            return sorted_keys ? "{" + filters + "," + limit + "," + query + "}"
                               : "{" + query + "," + filters + "," + limit + "}";
        }
        case 2: {
            const std::string title = R"("title":"Fix sampler normaliser for batch )" + n + R"(")";
            const std::string priority = R"("priority":"high")";
            const std::string assignees = R"("assignees":["alice","bob)" + n + R"("])";
            const std::string hours = R"("estimate_hours":)" + std::to_string(row % 9) + ".5";
            const std::string labels = R"("labels":["bug","perf"])";
            return sorted_keys ? "{" + assignees + "," + hours + "," + labels + "," + priority + "," + title + "}"
                               : "{" + title + "," + priority + "," + assignees + "," + hours + "," + labels + "}";
        }
        default: {
            const std::string path = R"("path":"src/serve/module_)" + n + R"(.cpp")";
            const std::string line = R"("line":)" + std::to_string(40 + row);
            const std::string old_text = R"("old":"int x = 0;")";
            const std::string new_text = R"("new":"long x = )" + n + R"(;")";
            const std::string edits = sorted_keys ? R"("edits":[{)" + line + "," + new_text + "," + old_text + "}]"
                                                  : R"("edits":[{)" + line + "," + old_text + "," + new_text + "}]";
            const std::string dry = R"("dry_run":false)";
            return sorted_keys ? "{" + dry + "," + edits + "," + path + "}"
                               : "{" + path + "," + edits + "," + dry + "}";
        }
    }
}

// The tokens of `text` for one grammar state: at each step the longest vocabulary token that matches the text and the
// grammar allows (the grammar's own mask decides), then a stop token once the text is consumed and the grammar accepts
// one. Returns the tokens accepted; stops early, with a message, if no token fits.
std::vector<TokenId> document_trajectory(const CompiledTokenConstraint& grammar,
                                         const Vocab& vocab,
                                         const std::unordered_map<std::string, TokenId>& by_text,
                                         std::size_t longest,
                                         std::size_t words,
                                         const std::string& text) {
    auto state = grammar.create_state();
    std::vector<std::int32_t> mask(words);
    std::vector<TokenId> out;
    std::size_t at = 0;
    while (!state->stopped()) {
        state->fill(mask);
        TokenId next = -1;
        for (std::size_t len = std::min(longest, text.size() - at); len > 0 && at < text.size(); --len) {
            const auto it = by_text.find(text.substr(at, len));
            if (it != by_text.end() && allowed(mask, it->second)) {
                next = it->second;
                at += len;
                break;
            }
        }
        if (next < 0) {
            if (at < text.size()) {
                std::fprintf(stderr, "no allowed token at byte %zu of %s\n", at, text.c_str());
                break;
            }
            for (TokenId s : vocab.stops) {
                if (allowed(mask, s)) {
                    next = s;
                    break;
                }
            }
            if (next < 0) {
                break;
            }
        }
        state->accept(next);
        out.push_back(next);
    }
    return out;
}

struct Arm {
    std::vector<double> round_ms;
    std::vector<std::uint64_t> mask_hash;  // per round, over all rows
};

std::uint64_t hash_masks(const std::vector<std::vector<std::int32_t>>& masks) {
    std::uint64_t h = 1469598103934665603ull;
    for (const auto& m : masks) {
        for (std::int32_t w : m) {
            h = (h ^ static_cast<std::uint32_t>(w)) * 1099511628211ull;
        }
    }
    return h;
}

struct ArmSpec {
    std::string name;
    std::uint32_t threads;  // 0: serial on the calling thread
};

// One arm's states, masks and pool for one pass.
struct ArmRun {
    std::vector<std::unique_ptr<TokenConstraintState>> states;
    std::vector<std::vector<std::int32_t>> masks;
    std::unique_ptr<surogate_fork::constraint::RowFillPool> pool;
};

// Every arm, interleaved round by round (see the file comment). Sample i of every arm is round i % rounds of pass
// i / rounds.
std::vector<Arm> run_interleaved(const std::vector<std::shared_ptr<const CompiledTokenConstraint>>& grammars,
                                 const std::vector<std::vector<TokenId>>& paths,
                                 std::size_t words,
                                 std::size_t warmup,
                                 std::size_t rounds,
                                 std::size_t passes,
                                 const std::vector<ArmSpec>& specs) {
    const std::size_t rows = paths.size();
    std::vector<Arm> arms(specs.size());
    for (std::size_t pass = 0; pass < passes; ++pass) {
        std::vector<ArmRun> runs(specs.size());
        for (std::size_t a = 0; a < specs.size(); ++a) {
            runs[a].states.resize(rows);
            for (std::size_t r = 0; r < rows; ++r) {
                runs[a].states[r] = grammars[r % grammars.size()]->create_state();
                for (std::size_t i = 0; i < warmup; ++i) {
                    runs[a].states[r]->accept(paths[r][i]);
                }
            }
            runs[a].masks.assign(rows, std::vector<std::int32_t>(words));
            if (specs[a].threads > 0) {
                runs[a].pool = std::make_unique<surogate_fork::constraint::RowFillPool>(specs[a].threads);
            }
        }
        for (std::size_t round = 0; round < rounds; ++round) {
            const std::size_t step = warmup + round;
            for (std::size_t k = 0; k < specs.size(); ++k) {
                const std::size_t a = (round + pass + k) % specs.size();
                ArmRun& run = runs[a];
                auto row_work = [&](std::size_t r) {
                    if (step < paths[r].size() && !run.states[r]->stopped()) {
                        run.states[r]->accept(paths[r][step]);
                    }
                    if (!run.states[r]->stopped()) {
                        run.states[r]->fill(run.masks[r]);
                    }
                };
                const auto start = std::chrono::steady_clock::now();
                if (run.pool) {
                    run.pool->for_each(rows, row_work);
                } else {
                    for (std::size_t r = 0; r < rows; ++r) {
                        row_work(r);
                    }
                }
                const auto stop = std::chrono::steady_clock::now();
                arms[a].round_ms.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
                arms[a].mask_hash.push_back(hash_masks(run.masks));
            }
        }
    }
    return arms;
}

// Calls of the encode callback, all of them and those made off the main thread.
std::atomic<std::uint64_t> g_encode_calls{0};
std::atomic<std::uint64_t> g_encode_calls_off_main{0};
std::thread::id g_main_thread;

double percentile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    return v[static_cast<std::size_t>(q * static_cast<double>(v.size() - 1) + 0.5)];
}

std::vector<double> paired_ratios(const Arm& arm, const Arm& serial) {
    std::vector<double> out(arm.round_ms.size());
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = arm.round_ms[i] / std::max(serial.round_ms[i], 1e-6);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: %s VOCAB_FILE [rows,...] [threads,...] [rounds] [warmup] [passes] [encode]\n",
                     argv[0]);
        return 2;
    }
    const Vocab vocab = load_vocab(argv[1]);
    const auto row_counts = parse_list(argc > 2 ? argv[2] : "16,32,64");
    const auto thread_counts = parse_list(argc > 3 ? argv[3] : "1,2,4");
    const std::size_t rounds_cap = argc > 4 ? std::stoul(argv[4]) : SIZE_MAX;
    const std::size_t warmup = argc > 5 ? std::stoul(argv[5]) : 0;
    const std::size_t passes = argc > 6 ? std::stoul(argv[6]) : 5;
    const std::string encode_mode = argc > 7 ? argv[7] : "greedy";
    if (passes == 0 || (encode_mode != "greedy" && encode_mode != "none")) {
        std::fprintf(stderr, "passes must be positive and encode greedy or none\n");
        return 2;
    }
    const std::size_t words = (vocab.tokens.size() + 31) / 32;
    g_main_thread = std::this_thread::get_id();
    std::printf("vocab %zu ids, %zu mask words, warmup %zu, passes %zu, encode %s, hardware threads %u\n",
                vocab.tokens.size(),
                words,
                warmup,
                passes,
                encode_mode.c_str(),
                std::thread::hardware_concurrency());
    std::unordered_map<std::string, TokenId> by_text;  // the plain (non-special, non-stop) tokens by their bytes
    std::size_t longest = 0;
    for (std::size_t t = 0; t < vocab.tokens.size(); ++t) {
        const std::string& token = vocab.tokens[t];
        if (token.empty() ||
            std::find(vocab.stops.begin(), vocab.stops.end(), static_cast<TokenId>(t)) != vocab.stops.end()) {
            continue;
        }
        by_text.emplace(token, static_cast<TokenId>(t));
        longest = std::max(longest, token.size());
    }

    // Greedy longest match over the plain tokens' bytes (see the file comment); counts its calls.
    std::function<std::vector<TokenId>(std::string_view)> encode;
    if (encode_mode == "greedy") {
        encode = [&by_text, longest](std::string_view text) {
            g_encode_calls.fetch_add(1, std::memory_order_relaxed);
            if (std::this_thread::get_id() != g_main_thread) {
                g_encode_calls_off_main.fetch_add(1, std::memory_order_relaxed);
            }
            std::vector<TokenId> out;
            std::string piece;
            for (std::size_t at = 0; at < text.size();) {
                std::size_t len = std::min(longest, text.size() - at);
                for (; len > 0; --len) {
                    piece.assign(text.substr(at, len));
                    const auto it = by_text.find(piece);
                    if (it != by_text.end()) {
                        out.push_back(it->second);
                        break;
                    }
                }
                if (len == 0) {
                    throw std::runtime_error("a byte with no token");
                }
                at += len;
            }
            return out;
        };
    }
    sinfer::JsonConstraintCompiler json(vocab.tokens, vocab.stops, encode);
    sinfer::ToolConstraintCompiler tools(vocab.tokens, vocab.stops);
    bool identical = true;
    for (const char* kind : {"json_schema", "tool_call"}) {
        std::vector<std::shared_ptr<const CompiledTokenConstraint>> grammars;
        const std::uint64_t compile_calls_before = g_encode_calls.load();
        for (std::size_t i = 0; i < std::size(kSchemas); ++i) {
            grammars.push_back(std::strcmp(kind, "json_schema") == 0
                                   ? json.compile(kSchemas[i])
                                   : tools.compile(tool_tag(kSchemas[i], "tool_" + std::to_string(i))));
        }
        const std::uint32_t max_rows = *std::max_element(row_counts.begin(), row_counts.end());
        std::vector<std::vector<TokenId>> all_paths(max_rows);
        std::size_t shortest = SIZE_MAX, longest_path = 0;
        for (std::uint32_t r = 0; r < max_rows; ++r) {
            const std::size_t schema = r % grammars.size();
            const bool json_kind = std::strcmp(kind, "json_schema") == 0;
            std::string text = document(schema, r, json_kind);
            if (!json_kind) {
                text = "<tool_call>\n{\"name\": \"tool_" + std::to_string(schema) + "\", \"arguments\": " + text +
                       "}\n</tool_call>";
            }
            all_paths[r] = document_trajectory(*grammars[schema], vocab, by_text, longest, words, text);
            shortest = std::min(shortest, all_paths[r].size());
            longest_path = std::max(longest_path, all_paths[r].size());
        }
        const std::size_t rounds = std::min(rounds_cap, shortest > warmup ? shortest - warmup : 0);
        std::printf("%s: %zu grammars, trajectories %zu-%zu tokens, %zu timed rounds x %zu passes, encode calls "
                    "while compiling and tokenizing the documents %llu\n",
                    kind,
                    grammars.size(),
                    shortest,
                    longest_path,
                    rounds,
                    passes,
                    static_cast<unsigned long long>(g_encode_calls.load() - compile_calls_before));
        std::vector<ArmSpec> specs = {{"serial", 0}, {"serial_control", 0}};
        for (std::uint32_t threads : thread_counts) {
            specs.push_back({"pool", threads});
        }
        for (std::uint32_t rows : row_counts) {
            std::vector<std::vector<TokenId>> paths(all_paths.begin(), all_paths.begin() + rows);
            const std::uint64_t calls_before = g_encode_calls.load(), off_before = g_encode_calls_off_main.load();
            const std::vector<Arm> arms = run_interleaved(grammars, paths, words, warmup, rounds, passes, specs);
            const std::uint64_t calls = g_encode_calls.load() - calls_before;
            const std::uint64_t off_main = g_encode_calls_off_main.load() - off_before;
            const Arm& serial = arms[0];
            const double serial_median = percentile(serial.round_ms, 0.5);
            std::printf("%s rows=%u arm=serial round_ms_median=%.3f round_ms_p90=%.3f us_per_row=%.1f samples=%zu\n",
                        kind,
                        rows,
                        serial_median,
                        percentile(serial.round_ms, 0.9),
                        1000.0 * serial_median / rows,
                        serial.round_ms.size());
            double null_control = 0;
            for (std::size_t a = 1; a < arms.size(); ++a) {
                const bool same = arms[a].mask_hash == serial.mask_hash;
                identical = identical && same;
                const auto ratios = paired_ratios(arms[a], serial);
                if (a == 1) {
                    null_control = percentile(ratios, 0.5);
                }
                std::printf("%s rows=%u arm=%s threads=%u round_ms_median=%.3f round_ms_p90=%.3f "
                            "fraction_of_serial=%.3f ratio_p10=%.3f ratio_p90=%.3f masks=%s\n",
                            kind,
                            rows,
                            specs[a].name.c_str(),
                            specs[a].threads,
                            percentile(arms[a].round_ms, 0.5),
                            percentile(arms[a].round_ms, 0.9),
                            percentile(ratios, 0.5),
                            percentile(ratios, 0.1),
                            percentile(ratios, 0.9),
                            same ? "identical" : "DIFFER");
            }
            std::printf("%s rows=%u encode_calls=%llu off_main_thread=%llu per_row_round=%.4f\n",
                        kind,
                        rows,
                        static_cast<unsigned long long>(calls),
                        static_cast<unsigned long long>(off_main),
                        static_cast<double>(calls) / static_cast<double>(rows * rounds * passes * arms.size()));
            std::printf("%s rows=%u null_control=%.3f verdict=%s\n",
                        kind,
                        rows,
                        null_control,
                        std::fabs(null_control - 1.0) <= 0.10 ? "VALID" : "NOISY");
        }
    }
    std::printf("MASKS %s\n", identical ? "identical" : "DIFFER");
    return identical ? 0 : 1;
}
