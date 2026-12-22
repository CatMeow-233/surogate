// Ledger T78: CPU replay of lookup drafting (surogate_fork/lookup_draft.h) on recorded token streams.
//
// Each stream is a prompt and the output the model is taken to produce. A round runs as
// launch_mtp_round and consume_mtp_round run it at temperature 0: the ledger is the prompt plus the
// output committed so far (its last token is the anchor), the drafts go to the verify, the
// accepted prefix is the longest one that matches the output, and one more output token is
// licensed. The engine's own Drafter makes the choice, so the replay measures the code the engine
// runs. The MTP head is not available on a CPU: its drafts are modelled, per column, as right with
// probability alpha while every earlier column was right (one Bernoulli draw per stream, output
// position and column, the same draws for every policy), and with probability alpha_copy instead
// where the lookup continuation at that column is the output token (the head copying what the
// text repeats). Its wrong drafts are tokens no stream holds.
//
//   lookup_replay STREAMS.bin WINDOW ALPHA ALPHA_COPY MIN_MATCH LONG_MATCH SEED
//
// prints one JSON object per stream and policy (head, lookup+head, lookup) on stdout.
#include "surogate_fork/lookup_draft.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

using Token = std::int32_t;
namespace ld = surogate_fork::lookup_draft;

struct Stream {
    std::string name;
    std::vector<Token> prompt;
    std::vector<Token> output;
};

std::vector<Stream> load(const char* path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "cannot read %s\n", path);
        std::exit(2);
    }
    auto read_u32 = [&] {
        std::uint32_t v = 0;
        in.read(reinterpret_cast<char*>(&v), 4);
        return v;
    };
    const std::uint32_t count = read_u32();
    std::vector<Stream> streams(count);
    for (auto& s : streams) {
        s.name.resize(read_u32());
        in.read(s.name.data(), static_cast<std::streamsize>(s.name.size()));
        s.prompt.resize(read_u32());
        s.output.resize(read_u32());
        in.read(reinterpret_cast<char*>(s.prompt.data()), static_cast<std::streamsize>(s.prompt.size() * 4));
        in.read(reinterpret_cast<char*>(s.output.data()), static_cast<std::streamsize>(s.output.size() * 4));
    }
    if (!in) {
        std::fprintf(stderr, "%s is truncated\n", path);
        std::exit(2);
    }
    return streams;
}

double uniform(std::uint64_t seed, std::uint64_t stream, std::uint64_t position, std::uint64_t column) {
    std::uint64_t x = seed * 0x9E3779B97F4A7C15ULL ^ stream * 0xBF58476D1CE4E5B9ULL ^ position * 0x94D049BB133111EBULL ^
                      (column + 1) * 0xD6E8FEB86659FD93ULL;
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
}

enum class Policy {
    Head,
    LookupHead,
    Lookup
};
const char* name_of(Policy p) {
    return p == Policy::Head ? "head" : p == Policy::LookupHead ? "lookup+head" : "lookup";
}

struct Result {
    std::uint64_t rounds = 0, tokens = 0, drafted = 0, accepted = 0, lookup_rounds = 0;
};

Result replay(const Stream& s,
              std::size_t index,
              Policy policy,
              std::uint32_t window,
              double alpha,
              double alpha_copy,
              const ld::Config& config,
              std::uint64_t seed,
              ld::Stats* stats) {
    Result r;
    if (s.output.empty()) {
        return r;
    }
    ld::Config on = config;
    on.enabled = true;
    ld::Drafter<Token> drafter(on);
    ld::Index<Token> oracle(on);  // the head model's view of "the text repeats here"
    std::vector<Token> ledger(s.prompt);
    ledger.push_back(s.output[0]);  // the prefill samples the first output token
    std::size_t pos = 1;
    r.tokens = 1;
    while (pos < s.output.size()) {
        const std::size_t remaining = s.output.size() - pos;  // budget left, in tokens
        const auto limit = static_cast<std::uint32_t>(std::min<std::size_t>(window, remaining - 1));
        std::array<Token, ld::kMaxDrafts> head{};
        std::uint32_t m = 0;
        if (policy != Policy::Lookup) {
            std::array<Token, ld::kMaxDrafts> copy{};
            oracle.sync(ledger);
            const auto hint = oracle.find(ledger, window, 0x7FFFFFFF, copy.data());
            bool right = true;
            for (std::uint32_t j = 0; j < window; ++j) {
                const bool in_range = pos + j < s.output.size();
                const Token truth = in_range ? s.output[pos + j] : -1;
                const double a = (j < hint.count && copy[j] == truth) ? alpha_copy : alpha;
                right = right && in_range && uniform(seed, index, pos, j) < a;
                head[j] = right ? truth : static_cast<Token>(-2 - static_cast<std::int32_t>(j));
            }
            m = window;
        }
        std::array<Token, ld::kMaxDrafts> drafts{};
        std::uint32_t count = 0;
        if (policy == Policy::Head) {
            drafts = head;
            count = m;
        } else {
            count =
                drafter.choose(0, 0, ledger, std::span<const Token>(head.data(), m), limit, 0x7FFFFFFF, drafts.data());
        }
        count = std::min(count, limit);
        std::uint32_t a = 0;
        while (a < count && drafts[a] == s.output[pos + a]) {
            ++a;
        }
        const std::span<const Token> licensed(s.output.data() + pos, a + 1);
        if (policy != Policy::Head) {
            drafter.observe(0, licensed, static_cast<std::int32_t>(a));
        }
        ledger.insert(ledger.end(), licensed.begin(), licensed.end());
        pos += a + 1;
        r.rounds += 1;
        r.tokens += a + 1;
        r.drafted += count;
        r.accepted += a;
    }
    if (policy != Policy::Head) {
        *stats = drafter.stats();
        r.lookup_rounds = stats->lookup_only + stats->chose_lookup;
    }
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 8) {
        std::fprintf(stderr, "usage: %s STREAMS.bin WINDOW ALPHA ALPHA_COPY MIN_MATCH LONG_MATCH SEED\n", argv[0]);
        return 2;
    }
    const auto streams = load(argv[1]);
    const auto window = static_cast<std::uint32_t>(std::strtoul(argv[2], nullptr, 10));
    const double alpha = std::strtod(argv[3], nullptr);
    const double alpha_copy = std::strtod(argv[4], nullptr);
    const ld::Config config = ld::parse("1", argv[5], argv[6], nullptr, nullptr, nullptr);
    const auto seed = static_cast<std::uint64_t>(std::strtoull(argv[7], nullptr, 10));
    if (window == 0 || window > 5) {
        std::fprintf(stderr, "WINDOW must be 1..5\n");
        return 2;
    }
    for (std::size_t i = 0; i < streams.size(); ++i) {
        for (Policy p : {Policy::Head, Policy::LookupHead, Policy::Lookup}) {
            ld::Stats st;
            const Result r = replay(streams[i], i, p, window, alpha, alpha_copy, config, seed, &st);
            std::printf("{\"stream\":\"%s\",\"policy\":\"%s\",\"window\":%u,\"rounds\":%llu,\"tokens\":%llu,"
                        "\"drafted\":%llu,\"accepted\":%llu,\"lookup_rounds\":%llu,\"agree\":%llu,"
                        "\"diverged\":%llu,\"learned\":%llu,\"lookup_right\":%llu,\"head_right\":%llu}\n",
                        streams[i].name.c_str(),
                        name_of(p),
                        window,
                        (unsigned long long)r.rounds,
                        (unsigned long long)r.tokens,
                        (unsigned long long)r.drafted,
                        (unsigned long long)r.accepted,
                        (unsigned long long)r.lookup_rounds,
                        (unsigned long long)st.agree,
                        (unsigned long long)st.diverged,
                        (unsigned long long)st.learned,
                        (unsigned long long)st.lookup_right,
                        (unsigned long long)st.head_right);
        }
    }
    return 0;
}
