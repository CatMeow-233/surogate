// GPU check of ledger T146 (surogate_fork/trtllm_moe_chain.h): with SUROGATE_FORK_SERVE_TRTLLM_MOE_CHAIN
// at 1, 2 or 3 the vendored TensorRT-LLM fused MoE writes the routed sums it writes with the switch off,
// bit for bit, eagerly and replayed from a captured CUDA graph. Built as sinfer_fork_trtllm_moe_chain_test
// by fork/native/cmake/fork_native.cmake (serve tests, sm_12x builds); exit 77 without a GPU the runner
// has kernels for.
//
// The routed half of a Qwen3.5-35B-A3B layer (hidden 2048, 256 experts, top 8, intermediate 512,
// SwiGLU) on random NVFP4 codes and finite E4M3 block scales, through sinfer::ops::detail::trtllm_moe
// itself (prepare, then run): two layers (two expert sets) sharing one workspace, rounds of 32, 7, 128
// and 2 tokens back to back without a synchronisation, so each layer's runner reuses the scratch the
// previous call's chain wrote (write-after-read across the chain boundary), and each round's expanded
// row count differs from the previous round's (doActivation reads it before its wait). Every call
// writes its own routed_sum block; the inputs and routing are copied in by a device-to-device copy
// right before the call, as the router's kernels write them in the engine.
//
// The switch is read once per process, so the binary runs itself as a child (--emit FILE) for each
// setting: 0, 1, 2, 3. XDG_CACHE_HOME points every child at one fresh directory: the first child tunes
// and stores the tactics, the others load them, so all four run the same GEMM configurations (a
// different tactic may round differently, which is not what this test is about). Each child runs the
// sequence eagerly, then captures it, replays the graph 4 times comparing each replay with the eager
// bytes. The parent requires every child's bytes to equal the off child's, and the round counts: every
// run() call with enable_pdl exactly when bit 1 is set (and PDL is available), every call folded
// exactly when bit 2 is set, none otherwise.

#include "surogate_fork/trtllm_moe_chain.h"

#include "ops/sparse_moe/trtllm/trtllm_moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace {

namespace chain = surogate_fork::trtllm_moe_chain;
namespace moe   = sinfer::ops::detail::trtllm_moe;

int failures = 0;

#define CHECK_CUDA(call)                                                                          \
    do {                                                                                          \
        const cudaError_t status_ = (call);                                                       \
        if (status_ != cudaSuccess) {                                                             \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(status_)); \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

struct Device {
    void* p           = nullptr;
    std::size_t bytes = 0;
    explicit Device(std::size_t size) : bytes(size) {
        CHECK_CUDA(cudaMalloc(&p, size));
        CHECK_CUDA(cudaMemset(p, 0, size));
    }
    ~Device() { (void)cudaFree(p); }
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
    template <class T> T* as() const { return static_cast<T*>(p); }
};

template <class T> std::unique_ptr<Device> upload(const std::vector<T>& values) {
    auto out = std::make_unique<Device>(values.size() * sizeof(T));
    CHECK_CUDA(cudaMemcpy(out->p, values.data(), out->bytes, cudaMemcpyHostToDevice));
    return out;
}

constexpr moe::Geometry kGeometry{2048, 256, 8, 512, moe::Activation::Swiglu};
constexpr std::array<std::int32_t, 4> kRounds{{32, 7, 128, 2}};
constexpr std::int32_t kWidest = 128;
constexpr int kLayers          = 2;
constexpr int kReplays         = 4;

struct Layer {
    std::unique_ptr<Device> gate_up_codes, gate_up_scales, down_codes, down_scales;
    std::unique_ptr<Device> gate_up_act, gate_up_alpha, down_act, down_alpha;
    moe::Nvfp4RoutedExperts view() const {
        moe::Nvfp4RoutedExperts e;
        e.gate_up_codes        = gate_up_codes->p;
        e.gate_up_block_scales = gate_up_scales->p;
        e.gate_up_act_scale    = gate_up_act->as<float>();
        e.gate_up_alpha        = gate_up_alpha->as<float>();
        e.down_codes           = down_codes->p;
        e.down_block_scales    = down_scales->p;
        e.down_act_scale       = down_act->as<float>();
        e.down_alpha           = down_alpha->as<float>();
        return e;
    }
};

std::vector<std::uint8_t> random_bytes(std::size_t count, int low, int high, std::mt19937& rng) {
    std::uniform_int_distribution<int> byte(low, high);
    std::vector<std::uint8_t> out(count);
    for (auto& b : out) { b = static_cast<std::uint8_t>(byte(rng)); }
    return out;
}

// Random E2M1 codes and finite E4M3 block scales (about 0.03 .. 2, 0x28 .. 0x40): [rows][k / 16] bytes
// in the 128 x 4 swizzle, whose size equals the plain layout's here (rows a multiple of 128, k / 16 of 4).
Layer random_layer(std::mt19937& rng) {
    const auto& g = kGeometry;
    Layer layer;
    const std::size_t up_rows = static_cast<std::size_t>(g.experts) * 2 * g.intermediate;
    const std::size_t dn_rows = static_cast<std::size_t>(g.experts) * g.hidden;
    layer.gate_up_codes  = upload(random_bytes(up_rows * g.hidden / 2, 0, 255, rng));
    layer.gate_up_scales = upload(random_bytes(up_rows * g.hidden / 16, 0x28, 0x40, rng));
    layer.down_codes     = upload(random_bytes(dn_rows * g.intermediate / 2, 0, 255, rng));
    layer.down_scales    = upload(random_bytes(dn_rows * g.intermediate / 16, 0x28, 0x40, rng));
    // The checkpoint's convention: act_scale = 6 * 448 / amax (amax about 1 here), alpha = 1 / (act * w).
    std::uniform_real_distribution<float> spread(0.75f, 1.25f);
    std::vector<float> up_act(g.experts), up_alpha(g.experts), dn_act(g.experts), dn_alpha(g.experts);
    for (int e = 0; e < g.experts; ++e) {
        up_act[e]   = 2688.0f * spread(rng);
        up_alpha[e] = 1.0f / (up_act[e] * 448.0f);
        dn_act[e]   = 2688.0f * spread(rng);
        dn_alpha[e] = 1.0f / (dn_act[e] * 448.0f);
    }
    layer.gate_up_act   = upload(up_act);
    layer.gate_up_alpha = upload(up_alpha);
    layer.down_act      = upload(dn_act);
    layer.down_alpha    = upload(dn_alpha);
    return layer;
}

struct Inputs {
    std::unique_ptr<Device> x_pool, ids_pool, scales_pool;   // what the "router" copies in
    std::unique_ptr<Device> x, ids, scales;                  // what run() reads
};

Inputs random_inputs(std::mt19937& rng) {
    const auto& g = kGeometry;
    const int rows = kLayers * static_cast<int>(kRounds.size()) * kWidest;
    std::uniform_real_distribution<float> value(-1.0f, 1.0f), weight(0.05f, 1.0f);
    std::vector<__nv_bfloat16> x(static_cast<std::size_t>(rows) * g.hidden);
    for (auto& v : x) { v = __float2bfloat16_rn(value(rng)); }
    std::vector<std::int32_t> ids(static_cast<std::size_t>(rows) * g.experts_per_token);
    std::vector<float> scales(ids.size());
    std::uniform_int_distribution<int> expert(0, g.experts - 1);
    for (int r = 0; r < rows; ++r) {
        float total = 0.0f;
        for (int k = 0; k < g.experts_per_token; ++k) {
            int id = 0;
            bool fresh = false;
            while (!fresh) {   // distinct experts per row, as top-k selects
                id    = expert(rng);
                fresh = true;
                for (int j = 0; j < k; ++j) { fresh = fresh && ids[r * g.experts_per_token + j] != id; }
            }
            ids[r * g.experts_per_token + k]    = id;
            scales[r * g.experts_per_token + k] = weight(rng);
            total += scales[r * g.experts_per_token + k];
        }
        for (int k = 0; k < g.experts_per_token; ++k) { scales[r * g.experts_per_token + k] /= total; }
    }
    Inputs in;
    in.x_pool      = upload(x);
    in.ids_pool    = upload(ids);
    in.scales_pool = upload(scales);
    in.x           = std::make_unique<Device>(static_cast<std::size_t>(kWidest) * g.hidden * sizeof(__nv_bfloat16));
    in.ids         = std::make_unique<Device>(static_cast<std::size_t>(kWidest) * g.experts_per_token * 4);
    in.scales      = std::make_unique<Device>(static_cast<std::size_t>(kWidest) * g.experts_per_token * 4);
    return in;
}

// The sequence: for each round width, for each layer, copy that call's rows in and run.
void sequence(const std::vector<Layer>& layers, const Inputs& in, const Device& workspace, const Device& out,
              cudaStream_t stream) {
    const auto& g   = kGeometry;
    int call        = 0;
    std::size_t at  = 0;
    for (const std::int32_t tokens : kRounds) {
        for (const Layer& layer : layers) {
            const std::size_t row0 = static_cast<std::size_t>(call) * kWidest;
            CHECK_CUDA(cudaMemcpyAsync(in.x->p, in.x_pool->as<__nv_bfloat16>() + row0 * g.hidden,
                                       static_cast<std::size_t>(tokens) * g.hidden * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(in.ids->p, in.ids_pool->as<std::int32_t>() + row0 * g.experts_per_token,
                                       static_cast<std::size_t>(tokens) * g.experts_per_token * 4,
                                       cudaMemcpyDeviceToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(in.scales->p, in.scales_pool->as<float>() + row0 * g.experts_per_token,
                                       static_cast<std::size_t>(tokens) * g.experts_per_token * 4,
                                       cudaMemcpyDeviceToDevice, stream));
            moe::run(g, in.x->as<__nv_bfloat16>(), tokens, in.ids->as<std::int32_t>(), in.scales->as<float>(),
                     layer.view(), workspace.p, workspace.bytes, out.as<float>() + at, stream);
            at += static_cast<std::size_t>(tokens) * g.hidden;
            ++call;
        }
    }
}

std::size_t output_floats() {
    std::size_t total = 0;
    for (const std::int32_t tokens : kRounds) { total += static_cast<std::size_t>(tokens) * kGeometry.hidden * kLayers; }
    return total;
}

std::vector<std::uint8_t> download(const Device& d) {
    std::vector<std::uint8_t> bytes(d.bytes);
    CHECK_CUDA(cudaMemcpy(bytes.data(), d.p, d.bytes, cudaMemcpyDeviceToHost));
    return bytes;
}

int emit(const char* path) {
    std::mt19937 rng(146);
    std::vector<Layer> layers;
    for (int l = 0; l < kLayers; ++l) { layers.push_back(random_layer(rng)); }
    const Inputs in = random_inputs(rng);
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    moe::prepare(kGeometry, layers[0].view(), kWidest, stream);
    const Device workspace(moe::workspace_bytes(kGeometry, kWidest));
    const Device out(output_floats() * sizeof(float));

    sequence(layers, in, workspace, out, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaGetLastError());
    const std::vector<std::uint8_t> eager = download(out);

    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    sequence(layers, in, workspace, out, stream);
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    for (int replay = 0; replay < kReplays; ++replay) {
        CHECK_CUDA(cudaMemsetAsync(out.p, 0xff, out.bytes, stream));
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        expect(download(out) == eager, "a graph replay writes the eager run's bytes");
    }
    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaStreamDestroy(stream));

    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(eager.data()), static_cast<std::streamsize>(eager.size()));
    const chain::Counts c = chain::counts();
    std::printf("rounds=%llu pdl=%llu folded=%llu widened=%llu\n", static_cast<unsigned long long>(c.rounds),
                static_cast<unsigned long long>(c.pdl_rounds), static_cast<unsigned long long>(c.folded),
                static_cast<unsigned long long>(c.widened));
    return file.good() && failures == 0 ? 0 : 1;
}

struct ChildResult {
    bool ok = false;
    std::vector<std::uint8_t> bytes;
    unsigned long long rounds = 0, pdl = 0, folded = 0, widened = 0;
};

// Runs this binary with --emit and the switch at `value`, XDG_CACHE_HOME at `cache`.
ChildResult run_child(const char* value, const std::string& cache) {
    ChildResult result;
    char self[4096];
    const ssize_t length = readlink("/proc/self/exe", self, sizeof self - 1);
    if (length <= 0) { return result; }
    self[length] = '\0';
    std::string pattern_text = cache + "/out_XXXXXX";
    std::vector<char> pattern_storage(pattern_text.begin(), pattern_text.end());
    pattern_storage.push_back('\0');
    char* pattern = pattern_storage.data();
    const int fd  = mkstemp(pattern);
    if (fd < 0) { return result; }
    close(fd);
    const std::string output = std::string(pattern) + ".log";
    const std::string settings[][2] = {{chain::kSwitch, value}, {"XDG_CACHE_HOME", cache}};
    std::vector<std::string> env_storage;
    for (char** e = environ; *e != nullptr; ++e) {
        bool replaced = false;
        for (const auto& setting : settings) {
            const std::string prefix = setting[0] + "=";
            replaced = replaced || std::strncmp(*e, prefix.c_str(), prefix.size()) == 0;
        }
        // The fused-finalize epilogue adds in completion order: not a bitwise comparison.
        replaced = replaced || std::strncmp(*e, "SUROGATE_SERVE_MOE_TRTLLM_FUSED_FINALIZE=", 41) == 0;
        if (!replaced) { env_storage.emplace_back(*e); }
    }
    for (const auto& setting : settings) { env_storage.push_back(setting[0] + "=" + setting[1]); }
    std::vector<char*> envp;
    for (auto& e : env_storage) { envp.push_back(e.data()); }
    envp.push_back(nullptr);
    std::string flag = "--emit", target = pattern;
    char* argv[] = {self, flag.data(), target.data(), nullptr};
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, 1, output.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    pid_t pid = 0;
    const int spawned = posix_spawn(&pid, self, &actions, nullptr, argv, envp.data());
    posix_spawn_file_actions_destroy(&actions);
    int status = 0;
    if (spawned == 0 && waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        std::ifstream file(pattern, std::ios::binary);
        result.bytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
        std::ifstream log(output);
        std::string line;
        while (std::getline(log, line)) {
            (void)std::sscanf(line.c_str(), "rounds=%llu pdl=%llu folded=%llu widened=%llu", &result.rounds,
                              &result.pdl, &result.folded, &result.widened);
        }
        result.ok = !result.bytes.empty();
    } else {
        std::ifstream log(output);
        std::fprintf(stderr, "child %s=%s failed:\n%s\n", chain::kSwitch, value,
                     std::string(std::istreambuf_iterator<char>(log), std::istreambuf_iterator<char>()).c_str());
    }
    std::remove(pattern);
    std::remove(output.c_str());
    return result;
}

} // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("skipped: no CUDA device");
        return 77;
    }
    if (!moe::available()) {
        std::puts("skipped: the fused MoE runner has no kernels for this device");
        return 77;
    }
    if (argc == 3 && std::strcmp(argv[1], "--emit") == 0) { return emit(argv[2]); }
    const char* tmp = std::getenv("TMPDIR");
    std::string cache_text = std::string(tmp != nullptr && *tmp != '\0' ? tmp : "/tmp") + "/sinfer_fork_t146_XXXXXX";
    std::vector<char> cache_storage(cache_text.begin(), cache_text.end());
    cache_storage.push_back('\0');
    if (mkdtemp(cache_storage.data()) == nullptr) {
        std::perror("mkdtemp");
        return 1;
    }
    const std::string cache = cache_storage.data();
    int major = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
    const bool pdl_available = major >= 9 && std::getenv("SUROGATE_SERVE_NO_PDL") == nullptr;
    const unsigned long long calls = kRounds.size() * kLayers;

    const ChildResult reference = run_child("0", cache);
    expect(reference.ok, "the off child ran, and its graph replays equal its eager run");
    for (const char* value : {"0", "1", "2", "3"}) {
        const int bits            = value[0] - '0';
        const ChildResult child   = bits == 0 ? reference : run_child(value, cache);
        const bool pdl            = (bits & 1) != 0 && pdl_available;
        const bool fold           = (bits & 2) != 0;
        std::fprintf(stderr, "%s=%s: rounds %llu, pdl %llu, folded %llu, widened %llu\n", chain::kSwitch, value,
                     child.rounds, child.pdl, child.folded, child.widened);
        expect(child.ok, "the child ran, and each of its graph replays equals its eager run");
        expect(child.bytes == reference.bytes, "every routed sum equals the off child's bit for bit");
        // run() is called once per call eagerly and once more while capturing.
        expect(child.rounds == 2 * calls, "every call went through run()");
        expect(child.pdl == (pdl ? 2 * calls : 0), "enable_pdl exactly when bit 1 is set and PDL is available");
        expect(child.folded == (fold ? 2 * calls : 0) && child.widened == (fold ? 0 : 2 * calls),
               "the finalize stores routed_sum exactly when bit 2 is set");
    }
    // The tactic file the first child stored and the directory: nothing of the test stays behind.
    std::error_code ignored;
    std::filesystem::remove_all(cache, ignored);
    if (failures != 0) {
        std::fprintf(stderr, "%d failures\n", failures);
        return 1;
    }
    std::puts("ok");
    return 0;
}
