// GPU check of ledger T145 (surogate_fork/nvfp4_decode_pdl.h): with SUROGATE_FORK_SERVE_NVFP4_DECODE_PDL
// at 1 or 2 the one-token NVFP4 GEMVs write the bytes they write with the switch off, eagerly and
// replayed from a captured CUDA graph, alone and behind T89's norm twins. Built as
// sinfer_fork_nvfp4_decode_pdl_test by fork/native/cmake/fork_native.cmake (serve tests); exit 77
// without a GPU.
//
// Two chains through the upstream launchers the hooks sit in, on random NVFP4 codes and E4M3 scales:
//   hidden 2560 (the 4B's shapes)
//     n  = rmsnorm(h)                            ops::rmsnorm (T89's CTA twin when T89 is on)
//     q, gate, k, v = Wqkvg n                     nvfp4_attn_input_decode_launch       [10240 x 2560]
//     h += Wo q                                   nvfp4_linear_add_decode_launch       [2560 x 4096]
//     n  = rmsnorm(h)
//     qkv, z = Wgdn n                             nvfp4_gdn_input_decode_launch        [12288 x 2560]
//     u  = Wu n                                   launch_nvfp4_decode (launch_exact)   [18432 x 2560]
//     h += Wd u[0:9216]                           nvfp4_linear_add_decode_launch       [2560 x 9216]
//     g  = Wg n                                   launch_nvfp4_decode (launch_generic) [2048 x 2560]
//   hidden 5120 (the 27B's MLP)
//     n  = rmsnorm(h)
//     s  = silu(Wgate n) * (Wup n)                nvfp4_linear_swiglu_decode_launch    [34816 x 5120]
//     h += Wdown s                                nvfp4_linear_add_decode_launch       [5120 x 17408]
// h is read and written by alternate kernels (read-after-write two launches apart, which only the
// transitive wait orders) and n is overwritten while the projections of the previous norm have read
// it (write-after-read). nvfp4_gdn_snapshot_decode_launch (conv-state epilogue) is not run here: its
// twin is the same template, checked by the SASS rules and the pins of test_nvfp4_decode_pdl.py.
//
// The switches are read once per process, so the binary runs itself as a child (--emit FILE) for six
// settings of T89 / T145: 0/0, 0/1, 0/2, 1/0, 1/1, 1/2. Each child runs both chains eagerly, then
// captures them (the reset of h from its initial value included), replays the graph 8 times comparing
// each replay with the eager bytes, then 8 times back to back and compares once. The parent requires
// every child's bytes to equal the 0/0 child's, and the launch counts: dependent GEMV and SwiGLU GEMV
// launches in the selected mode exactly when T145 is 1 or 2 (on sm_90 and above), none otherwise.

#include "surogate_fork/nvfp4_decode_pdl.h"

#include "api/ops/rmsnorm.h"
#include "core/tensor.h"
#include "ops/attn_input_proj/nvfp4/nvfp4_attn_input_plan.h"
#include "ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_plan.h"
#include "ops/linear/nvfp4/nvfp4_launch.h"
#include "ops/linear_add/nvfp4/nvfp4_linear_add_plan.h"
#include "ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_plan.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

namespace pdl    = surogate_fork::nvfp4_decode_pdl;
namespace detail = sinfer::ops::detail;
using sinfer::DType;
using sinfer::Tensor;
using sinfer::Weight;

constexpr const char* kT89 = "SUROGATE_FORK_SERVE_DECODE_PDL";
int failures               = 0;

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

std::unique_ptr<Device> upload(const std::vector<std::uint8_t>& bytes) {
    auto out = std::make_unique<Device>(bytes.size());
    CHECK_CUDA(cudaMemcpy(out->p, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    return out;
}

std::vector<std::uint8_t> download(const Device& d) {
    std::vector<std::uint8_t> out(d.bytes);
    CHECK_CUDA(cudaMemcpy(out.data(), d.p, d.bytes, cudaMemcpyDeviceToHost));
    return out;
}

// Random BF16 in [-1, 1).
std::unique_ptr<Device> random_bf16(int count, std::mt19937& rng) {
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(count) * 2);
    for (int i = 0; i < count; ++i) {
        const __nv_bfloat16 b = __float2bfloat16_rn(value(rng));
        std::memcpy(bytes.data() + 2 * i, &b, 2);
    }
    return upload(bytes);
}

// An NVFP4 weight of n x k: random E2M1 codes (n * k / 2 bytes) and finite E4M3 block scales in the
// 128 x 4 tiled layout (n * k / 16 bytes; the launchers index it, the bytes are random), divisor 64.
struct Nvfp4 {
    std::unique_ptr<Device> codes, scales;
    Weight weight{};
};

Nvfp4 random_weight(int n, int k, std::mt19937& rng) {
    Nvfp4 w;
    std::uniform_int_distribution<int> byte(0, 255), scale(0x28, 0x40); // E4M3 about 0.03 .. 2
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(n) * k / 2), scales(static_cast<std::size_t>(n) * k / 16);
    for (auto& b : codes) { b = static_cast<std::uint8_t>(byte(rng)); }
    for (auto& b : scales) { b = static_cast<std::uint8_t>(scale(rng)); }
    w.codes                       = upload(codes);
    w.scales                      = upload(scales);
    w.weight.qtype                = sinfer::QType::NVFP4;
    w.weight.n                    = n;
    w.weight.k                    = k;
    w.weight.qdata                = w.codes->p;
    w.weight.scales               = w.scales->p;
    w.weight.weight_scale_divisor = 64.0f;
    return w;
}

Tensor column(const Device& d, int rows, int offset = 0) {
    return Tensor(static_cast<std::uint8_t*>(d.p) + static_cast<std::size_t>(offset) * 2, DType::BF16, {rows, 1});
}

struct Chains {
    std::mt19937 rng{20261224};
    // hidden 2560
    std::unique_ptr<Device> h_init = random_bf16(2560, rng), h = std::make_unique<Device>(2560 * 2),
                            norm = random_bf16(2560, rng), n = std::make_unique<Device>(2560 * 2),
                            q = std::make_unique<Device>(4096 * 2), gate = std::make_unique<Device>(4096 * 2),
                            k = std::make_unique<Device>(1024 * 2), v = std::make_unique<Device>(1024 * 2),
                            qkv = std::make_unique<Device>(8192 * 2), z = std::make_unique<Device>(4096 * 2),
                            u = std::make_unique<Device>(18432 * 2), g = std::make_unique<Device>(2048 * 2);
    Nvfp4 attn = random_weight(10240, 2560, rng), o = random_weight(2560, 4096, rng),
          gdn = random_weight(12288, 2560, rng), up = random_weight(18432, 2560, rng),
          down = random_weight(2560, 9216, rng), generic = random_weight(2048, 2560, rng);
    // hidden 5120
    std::unique_ptr<Device> h5_init = random_bf16(5120, rng), h5 = std::make_unique<Device>(5120 * 2),
                            norm5 = random_bf16(5120, rng), n5 = std::make_unique<Device>(5120 * 2),
                            s = std::make_unique<Device>(17408 * 2);
    Nvfp4 gate_up = random_weight(34816, 5120, rng), down5 = random_weight(5120, 17408, rng);

    void run(cudaStream_t stream) {
        CHECK_CUDA(cudaMemcpyAsync(h->p, h_init->p, h->bytes, cudaMemcpyDeviceToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(h5->p, h5_init->p, h5->bytes, cudaMemcpyDeviceToDevice, stream));
        Tensor th = column(*h, 2560), tn = column(*n, 2560), tw = column(*norm, 2560);
        Tensor tq = column(*q, 4096), tgate = column(*gate, 4096), tk = column(*k, 1024), tv = column(*v, 1024);
        Tensor tqkv = column(*qkv, 8192), tz = column(*z, 4096), tu = column(*u, 18432), tg = column(*g, 2048);
        Tensor tu_low = column(*u, 9216);
        sinfer::ops::rmsnorm(th, tw, 1e-6f, false, tn, stream);
        detail::nvfp4_attn_input_decode_launch(tn, attn.weight, tq, tgate, tk, tv, stream);
        detail::nvfp4_linear_add_decode_launch(tq, o.weight, th, stream);
        sinfer::ops::rmsnorm(th, tw, 1e-6f, false, tn, stream);
        detail::nvfp4_gdn_input_decode_launch(tn, gdn.weight, tqkv, tz, stream);
        detail::launch_nvfp4_decode(tn, up.weight, tu, stream);
        detail::nvfp4_linear_add_decode_launch(tu_low, down.weight, th, stream);
        detail::launch_nvfp4_decode(tn, generic.weight, tg, stream);

        Tensor th5 = column(*h5, 5120), tn5 = column(*n5, 5120), tw5 = column(*norm5, 5120), ts = column(*s, 17408);
        sinfer::ops::rmsnorm(th5, tw5, 1e-6f, false, tn5, stream);
        detail::nvfp4_linear_swiglu_decode_launch(tn5, gate_up.weight, ts, stream);
        detail::nvfp4_linear_add_decode_launch(ts, down5.weight, th5, stream);
    }

    std::vector<std::uint8_t> outputs() const {
        std::vector<std::uint8_t> all;
        for (const Device* d : {h.get(), n.get(), q.get(), gate.get(), k.get(), v.get(), qkv.get(), z.get(), u.get(),
                                g.get(), h5.get(), n5.get(), s.get()}) {
            const auto bytes = download(*d);
            all.insert(all.end(), bytes.begin(), bytes.end());
        }
        return all;
    }
};

int emit(const char* path) {
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    Chains chains;
    chains.run(stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    const std::vector<std::uint8_t> eager = chains.outputs();

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    chains.run(stream);
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    for (int replay = 0; replay < 8; ++replay) {
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        expect(chains.outputs() == eager, "a graph replay writes the eager run's bytes");
    }
    for (int replay = 0; replay < 8; ++replay) { CHECK_CUDA(cudaGraphLaunch(exec, stream)); }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    expect(chains.outputs() == eager, "back-to-back replays end on the eager run's bytes");
    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaStreamDestroy(stream));

    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(eager.data()), static_cast<std::streamsize>(eager.size()));
    const pdl::LaunchCounts counts = pdl::launch_counts();
    std::printf("launches");
    for (int kind = 0; kind < pdl::kKinds; ++kind) {
        std::printf(" k%dw=%llu k%dp=%llu", kind, static_cast<unsigned long long>(counts.by_kind[kind][0]), kind,
                    static_cast<unsigned long long>(counts.by_kind[kind][1]));
    }
    std::printf("\n");
    return file.good() && failures == 0 ? 0 : 1;
}

struct ChildResult {
    bool ok = false;
    std::vector<std::uint8_t> bytes;
    unsigned long long by_kind[pdl::kKinds][2] = {};
};

// Runs this binary with --emit, T89 at `t89` and T145 at `t145` (environment otherwise inherited).
ChildResult run_child(const char* t89, const char* t145) {
    ChildResult result;
    char self[4096];
    const ssize_t length = readlink("/proc/self/exe", self, sizeof self - 1);
    if (length <= 0) { return result; }
    self[length] = '\0';
    const char* tmp = std::getenv("TMPDIR");
    std::string pattern_text = std::string(tmp != nullptr && *tmp != '\0' ? tmp : "/tmp") +
                               "/sinfer_fork_nvfp4_decode_pdl_XXXXXX";
    std::vector<char> pattern_storage(pattern_text.begin(), pattern_text.end());
    pattern_storage.push_back('\0');
    char* pattern = pattern_storage.data();
    const int fd  = mkstemp(pattern);
    if (fd < 0) { return result; }
    close(fd);
    const std::string output = std::string(pattern) + ".log";
    const std::string settings[][2] = {{kT89, t89}, {pdl::kSwitch, t145}};
    std::vector<std::string> env_storage;
    for (char** e = environ; *e != nullptr; ++e) {
        bool replaced = false;
        for (const auto& setting : settings) {
            const std::string prefix = setting[0] + "=";
            replaced = replaced || std::strncmp(*e, prefix.c_str(), prefix.size()) == 0;
        }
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
        std::string word;
        while (log >> word) {
            int kind = 0;
            char m   = 0;
            unsigned long long n = 0;
            if (std::sscanf(word.c_str(), "k%d%c=%llu", &kind, &m, &n) == 3 && kind >= 0 && kind < pdl::kKinds &&
                (m == 'w' || m == 'p')) {
                result.by_kind[kind][m == 'p' ? 1 : 0] = n;
            }
        }
        result.ok = !result.bytes.empty();
    } else {
        std::ifstream log(output);
        std::fprintf(stderr, "child %s=%s %s=%s failed:\n%s\n", kT89, t89, pdl::kSwitch, t145,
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
    if (argc == 3 && std::strcmp(argv[1], "--emit") == 0) { return emit(argv[2]); }
    int major = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
    // Below sm_90 (or with SUROGATE_SERVE_NO_PDL) the switch stays off: nothing to count.
    const bool supported = major >= 9 && std::getenv("SUROGATE_SERVE_NO_PDL") == nullptr;
    const ChildResult reference = run_child("0", "0");
    expect(reference.ok, "the child with both switches off ran, and its graph replays equal its eager run");
    struct Setting { const char* t89; const char* t145; };
    for (const Setting setting : {Setting{"0", "0"}, Setting{"0", "1"}, Setting{"0", "2"}, Setting{"1", "0"},
                                  Setting{"1", "1"}, Setting{"1", "2"}}) {
        const bool on = setting.t145[0] != '0' && supported;
        const int mode = setting.t145[0] == '2' ? 1 : 0;
        const bool off_off = setting.t89[0] == '0' && setting.t145[0] == '0';
        const ChildResult child = off_off ? reference : run_child(setting.t89, setting.t145);
        std::fprintf(stderr, "T89=%s T145=%s: dependent launches", setting.t89, setting.t145);
        for (int kind = 0; kind < pdl::kKinds; ++kind) {
            std::fprintf(stderr, " k%d wait=%llu prefetch=%llu", kind, child.by_kind[kind][0], child.by_kind[kind][1]);
        }
        std::fprintf(stderr, "\n");
        expect(child.ok, "the child ran, and each of its graph replays equals its eager run");
        expect(child.bytes == reference.bytes, "every output equals the all-off child's bit for bit");
        for (int kind = 0; kind < pdl::kKinds; ++kind) {
            expect(on ? child.by_kind[kind][mode] > 0 && child.by_kind[kind][1 - mode] == 0
                      : child.by_kind[kind][0] == 0 && child.by_kind[kind][1] == 0,
                   "the GEMV twins launch in the selected mode exactly when T145 is 1 or 2");
        }
    }
    if (failures != 0) {
        std::fprintf(stderr, "%d failures\n", failures);
        return 1;
    }
    std::puts("ok");
    return 0;
}
