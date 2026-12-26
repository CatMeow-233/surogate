// Tail-bucket KL for offline top-K distillation (fork ledger T71).
// Built into integration-tests by fork/native/cmake/fork_native.cmake; needs a CUDA GPU, skipped otherwise. The CPU
// side is fork/patches/tests/native/test_kd_tail_bucket.py (the same kernels compiled as host C++ against a float64
// autograd oracle). Here the GPU kernels run the production launchers (kd_normalize_teacher_topk,
// surogate_fork::kd_tail::prepare_rows, fused_cross_entropy_backward for V <= 65536 and
// chunked_cross_entropy_backward above) on FP32 logits, and the test requires:
//   - tail rows: dlogits within 2e-5 (relative to the row's largest gradient) of the float64 gradient
//     dloss * (ce_w (p - onehot) + kd_w g), g = p - Q at kept ids and p (1 - Q_T / P_T) elsewhere, and the KD loss
//     within 1e-4 of the float64 bucket KL; for a student tail P_T below 1e-3 the tail term follows its tangent
//     (surogate_fork/kd_tail_bucket.h), compared within 2e-3 because P_T carries the FP32 logsumexp's error;
//   - rows without a resolvable tail (K covering the vocabulary, a teacher tail below 1e-3) and masked rows: bitwise
//     equal dlogits to the zero-policy launch (tail_ratio null), and the same KD loss within 1e-6
//     relative (the row blocks add it with atomicAdd in completion order, so its last bit is not reproducible);
//   - capture's placeholders for teacher-only tokens (id 0, lp = -inf, also next to a real kept id 0) are neither
//     kept nor student mass: the same float64 gradient as without them.
#include <catch2/catch_test_macros.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "kernels/kernels.h"
#include "surogate_fork/kd_tail_bucket.h"

namespace {

namespace kt = surogate_fork::kd_tail;

void require_cuda(cudaError_t status) {
    REQUIRE(status == cudaSuccess);
}

bool have_gpu() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

template <typename T>
struct Buffer {
    T* ptr = nullptr;
    size_t count = 0;
    explicit Buffer(size_t n)
        : count(n) {
        require_cuda(cudaMalloc(&ptr, std::max<size_t>(n, 1) * sizeof(T)));
    }
    ~Buffer() {
        cudaFree(ptr);
    }
    void put(const std::vector<T>& v) {
        require_cuda(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> out(count);
        require_cuda(cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

constexpr float kCe = 0.5f, kKd = 0.5f, kMinMass = 1e-3f;

struct Batch {
    int rows, V, K;
    std::vector<float> logits, lp, dloss, lse;
    std::vector<int> ids, targets;
};

/// Student logits N(0, 2); teacher a full softmax of N(0, 2) / temp whose top-K logprobs are stored in fp16 (as the
/// sidecars hold them). K = V keeps every id.
Batch make_batch(int rows, int V, int K, float temp, uint32_t seed) {
    Batch b{rows, V, K, {}, {}, {}, {}, {}, {}};
    std::mt19937 gen(seed);
    std::normal_distribution<float> normal(0.0f, 2.0f);
    b.logits.resize(static_cast<size_t>(rows) * V);
    b.lp.resize(static_cast<size_t>(rows) * K);
    b.ids.resize(static_cast<size_t>(rows) * K);
    b.targets.resize(rows);
    b.dloss.assign(rows, 1.0f / rows);
    b.lse.resize(rows);
    std::vector<double> t(V);
    std::vector<int> order(V);
    for (int r = 0; r < rows; ++r) {
        double m = -INFINITY;
        for (int i = 0; i < V; ++i) {
            b.logits[static_cast<size_t>(r) * V + i] = normal(gen);
            t[i] = normal(gen) / temp;
            m = std::max(m, t[i]);
        }
        double s = 0;
        for (int i = 0; i < V; ++i)
            s += std::exp(t[i] - m);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int c) { return t[a] > t[c]; });
        for (int k = 0; k < K; ++k) {
            b.ids[static_cast<size_t>(r) * K + k] = order[k];
            b.lp[static_cast<size_t>(r) * K + k] =
                __half2float(__float2half(static_cast<float>(t[order[k]] - m - std::log(s))));
        }
        b.targets[r] = static_cast<int>(gen() % V);
        double zm = -INFINITY, zs = 0;
        for (int i = 0; i < V; ++i)
            zm = std::max(zm, double(b.logits[static_cast<size_t>(r) * V + i]));
        for (int i = 0; i < V; ++i)
            zs += std::exp(double(b.logits[static_cast<size_t>(r) * V + i]) - zm);
        b.lse[r] = static_cast<float>(zm + std::log(zs));
    }
    return b;
}

struct Result {
    std::vector<float> d, ratio;
    float kd_loss;
};

Result run(const Batch& b, bool tail) {
    const size_t n = static_cast<size_t>(b.rows) * b.V, nk = static_cast<size_t>(b.rows) * b.K;
    Buffer<float> logits(n), lp(nk), q(nk), lse(b.rows), dloss(b.rows), ratio(2 * static_cast<size_t>(b.rows)), accum(1);
    Buffer<int> ids(nk), targets(b.rows);
    logits.put(b.logits);
    lp.put(b.lp);
    lse.put(b.lse);
    dloss.put(b.dloss);
    ids.put(b.ids);
    targets.put(b.targets);
    require_cuda(cudaMemset(accum.ptr, 0, sizeof(float)));
    require_cuda(cudaMemset(ratio.ptr, 0, ratio.count * sizeof(float)));
    kd_normalize_teacher_topk(q.ptr, lp.ptr, ids.ptr, targets.ptr, b.rows, b.K, b.V, 1.0f, nullptr);
    KdBackwardArgs kd;
    kd.ids = ids.ptr;
    kd.q = q.ptr;
    kd.lse_tau = lse.ptr;
    kd.inv_tau = 1.0f;
    kd.ce_w = kCe;
    kd.kd_scale = kKd;
    kd.tau_sq = 1.0f;
    kd.kd_loss_accum = accum.ptr;
    kd.K = b.K;
    if (tail) {
        kt::prepare_rows(ratio.ptr,
                         q.ptr,
                         logits.ptr,
                         false,
                         lse.ptr,
                         ids.ptr,
                         lp.ptr,
                         targets.ptr,
                         b.rows,
                         b.K,
                         b.V,
                         b.V,
                         1.0f,
                         0.0f,
                         kMinMass,
                         accum.ptr,
                         1.0f,
                         nullptr);
        kd.tail_ratio = ratio.ptr;
    }
    if (b.V > CROSS_ENTROPY_MAX_FUSED_SIZE) {
        chunked_cross_entropy_backward(logits.ptr,
                                       logits.ptr,
                                       lse.ptr,
                                       dloss.ptr,
                                       targets.ptr,
                                       b.rows,
                                       b.V,
                                       b.V,
                                       0.0f,
                                       nullptr,
                                       &kd);
    } else {
        fused_cross_entropy_backward(logits.ptr,
                                     logits.ptr,
                                     lse.ptr,
                                     dloss.ptr,
                                     targets.ptr,
                                     b.rows,
                                     b.V,
                                     b.V,
                                     0.0f,
                                     nullptr,
                                     &kd);
    }
    require_cuda(cudaDeviceSynchronize());
    std::vector<float> r = ratio.get();
    r.resize(b.rows);  // the second half holds c
    return {logits.get(), r, accum.get()[0]};
}

/// float64 tail-bucket gradient and loss of one row (rows without a tail use the renormalized loss, as the kernels).
double reference_row(const Batch& b, int r, std::vector<double>& grad) {
    const int V = b.V, K = b.K;
    grad.assign(V, 0.0);
    std::vector<double> p(V);
    double m = -INFINITY, s = 0;
    for (int i = 0; i < V; ++i)
        m = std::max(m, double(b.logits[static_cast<size_t>(r) * V + i]));
    for (int i = 0; i < V; ++i)
        s += std::exp(double(b.logits[static_cast<size_t>(r) * V + i]) - m);
    for (int i = 0; i < V; ++i)
        p[i] = std::exp(double(b.logits[static_cast<size_t>(r) * V + i]) - m) / s;
    double sq = 0, sp = 0;
    std::vector<char> kept(V, 0);
    for (int k = 0; k < K; ++k) {
        const int id = b.ids[static_cast<size_t>(r) * K + k];
        if (!(std::exp(b.lp[static_cast<size_t>(r) * K + k]) > 0.0f)) continue;  // not kept (as the kernels: expf)
        sq += std::exp(double(b.lp[static_cast<size_t>(r) * K + k]));
        sp += p[id];
        kept[id] = 1;
    }
    const double qt = 1 - sq;
    const bool tail = K < V && qt >= kMinMass;
    const double mm = kMinMass, pt = 1 - sp;
    const double rr = tail ? qt / std::max(pt, mm) : 0.0;
    const double cc = tail && pt < mm ? 1 - qt * (1 - pt / mm) : 1.0;
    double kl = !tail ? 0.0 : pt < mm ? qt * (std::log(qt / mm) + 1 - pt / mm) : qt * std::log(qt / pt);
    for (int i = 0; i < V; ++i)
        grad[i] = kKd * p[i] * (kept[i] ? cc : cc - rr) + kCe * (p[i] - (i == b.targets[r]));
    for (int k = 0; k < K; ++k) {
        const int id = b.ids[static_cast<size_t>(r) * K + k];
        if (!(std::exp(b.lp[static_cast<size_t>(r) * K + k]) > 0.0f)) continue;
        const double Q = std::exp(double(b.lp[static_cast<size_t>(r) * K + k])) / (tail ? 1.0 : sq);
        grad[id] -= kKd * Q;
        kl += Q * (std::log(Q) - std::log(p[id]));
    }
    for (int i = 0; i < V; ++i)
        grad[i] *= b.dloss[r];
    return kl;
}

/// What surogate/distill/capture.py writes for teacher-only tokens: id 0 with logprob -inf in the last `count`
/// entries of a row. In even rows token 0 is also a real kept id (the teacher's top entry relabelled to 0).
void add_capture_placeholders(Batch& b, int count) {
    for (int r = 0; r < b.rows; ++r) {
        int* ids = b.ids.data() + static_cast<size_t>(r) * b.K;
        float* lp = b.lp.data() + static_cast<size_t>(r) * b.K;
        if (r % 2 == 0 && std::find(ids, ids + b.K - count, 0) == ids + b.K - count) ids[0] = 0;
        for (int k = b.K - count; k < b.K; ++k) {
            ids[k] = 0;
            lp[k] = -INFINITY;
        }
        b.logits[static_cast<size_t>(r) * b.V] += 6.0f;  // real student mass on token 0
    }
    for (int r = 0; r < b.rows; ++r) {  // the forward's logsumexp of the changed logits
        double zm = -INFINITY, zs = 0;
        for (int i = 0; i < b.V; ++i)
            zm = std::max(zm, double(b.logits[static_cast<size_t>(r) * b.V + i]));
        for (int i = 0; i < b.V; ++i)
            zs += std::exp(double(b.logits[static_cast<size_t>(r) * b.V + i]) - zm);
        b.lse[r] = static_cast<float>(zm + std::log(zs));
    }
}

/// Shift each row's kept logits so that the student's mass outside them is `mass`, and renew the logsumexp.
void make_student_confident(Batch& b, double mass) {
    for (int r = 0; r < b.rows; ++r) {
        float* z = b.logits.data() + static_cast<size_t>(r) * b.V;
        std::vector<char> kept(b.V, 0);
        for (int k = 0; k < b.K; ++k)
            kept[b.ids[static_cast<size_t>(r) * b.K + k]] = 1;
        double in = 0, out = 0;
        for (int i = 0; i < b.V; ++i)
            (kept[i] ? in : out) += std::exp(double(z[i]));
        const float shift = static_cast<float>(std::log(out / in) + std::log1p(-mass) - std::log(mass));
        double zm = -INFINITY, zs = 0;
        for (int i = 0; i < b.V; ++i) {
            if (kept[i]) z[i] += shift;
            zm = std::max(zm, double(z[i]));
        }
        for (int i = 0; i < b.V; ++i)
            zs += std::exp(double(z[i]) - zm);
        b.lse[r] = static_cast<float>(zm + std::log(zs));
    }
}

void require_reference(const Batch& b, const Result& got, double rtol = 2e-5, double loss_rtol = 1e-4,
                       bool expect_tail = true) {
    double kl = 0;
    std::vector<double> grad;
    for (int r = 0; r < b.rows; ++r) {
        kl += reference_row(b, r, grad);
        if (expect_tail) {
            REQUIRE(got.ratio[r] > 0.0f);
        } else {
            REQUIRE(got.ratio[r] == 0.0f);
        }
        double scale = 0, err = 0;
        for (int i = 0; i < b.V; ++i) {
            scale = std::max(scale, std::fabs(grad[i]));
            const double diff = std::fabs(grad[i] - double(got.d[static_cast<size_t>(r) * b.V + i]));
            if (!std::isfinite(diff)) FAIL("non-finite gradient error at row " << r << " id " << i);
            err = std::max(err, diff);
        }
        INFO("V " << b.V << " row " << r << " max error " << err << " scale " << scale);
        REQUIRE(err <= rtol * scale);
    }
    INFO("kd loss " << got.kd_loss << " reference " << kl);
    REQUIRE(std::fabs(got.kd_loss - kl) <= loss_rtol * std::max(1.0, std::fabs(kl)));
}

}  // namespace

TEST_CASE("KD tail bucket: the GPU gradient is the float64 bucket gradient", "[kd-tail-bucket][cuda]") {
    if (!have_gpu()) SKIP("no CUDA device");
    for (const int V : {32000, 151936}) {  // the fused kernel, then the chunked one
        const Batch b = make_batch(8, V, 64, 1.5f, static_cast<uint32_t>(V));
        require_reference(b, run(b, true));
    }
}

TEST_CASE("KD tail bucket: capture's -inf placeholders are not kept", "[kd-tail-bucket][cuda]") {
    if (!have_gpu()) SKIP("no CUDA device");
    for (const int V : {32000, 151936}) {
        Batch b = make_batch(4, V, 64, 1.5f, static_cast<uint32_t>(V) + 1);
        add_capture_placeholders(b, 3);
        require_reference(b, run(b, true));
    }
}

TEST_CASE("KD zero policy: a cross-warp placeholder cannot overwrite id 0", "[kd-tail-bucket][cuda]") {
    if (!have_gpu()) SKIP("no CUDA device");
    constexpr int rows = 64, K = 64;
    for (const int V : {32000, 151936}) {
        Batch b{rows, V, K};
        b.logits.assign(rows * V, 0.0f);
        b.lse.assign(rows, static_cast<float>(std::log(V - 1 + std::exp(9.0))));
        b.dloss.assign(rows, 1.0f);
        b.targets.assign(rows, K);
        b.ids.resize(rows * K);
        b.lp.assign(rows * K, -12.0f);
        for (int r = 0; r < rows; ++r) {
            b.logits[r * V] = 9.0f;  // visible dense gradient even when id 0 is only padding
            const int base = r * K;
            std::iota(b.ids.begin() + base, b.ids.begin() + base + K, 0);
            if (r % 2) b.ids[base] = 63;  // control: no real id 0
            b.lp[base] = __half2float(__float2half(-0.0005f));  // Q_T < min_mass after FP16 rounding
            b.ids[base + 63] = 0;
            b.lp[base + 63] = -INFINITY;
        }
        for (bool tail : {false, true}) {
            CAPTURE(V, tail);
            // Both instantiations used to race, so compare each to the oracle, not to each other.
            require_reference(b, run(b, tail), 2e-5, 1e-4, /*expect_tail=*/false);
        }
    }
}

TEST_CASE("KD rows without teacher mass retain only CE", "[kd-tail-bucket][cuda]") {
    if (!have_gpu()) SKIP("no CUDA device");
    for (const int V : {32000, 151936}) {
        constexpr int K = 64;
        Batch b{2, V, K};
        b.logits.assign(2 * V, 0.0f);
        b.lse.assign(2, static_cast<float>(std::log(V)));
        b.dloss.assign(2, 1.0f);
        b.targets.assign(2, 3);
        b.ids.assign(2 * K, 0);
        b.lp.assign(2 * K, -INFINITY);
        // Row 1 must keep its dense KD gradient in every chunk.
        b.ids.back() = V - 1;
        b.lp.back() = 0.0f;
        const Result normal = run(b, false);
        require_reference(b, normal, 2e-5, 1e-4, /*expect_tail=*/false);
        const Result bucket = run(b, true);
        REQUIRE(bucket.ratio[0] == 1.0f);
        REQUIRE(bucket.ratio[1] == 0.0f);
        REQUIRE(bucket.d == normal.d);
        REQUIRE(bucket.kd_loss == normal.kd_loss);
    }
}

TEST_CASE("KD tail bucket: a vanishing student tail follows the tangent", "[kd-tail-bucket][cuda]") {
    if (!have_gpu()) SKIP("no CUDA device");
    for (const int V : {32000, 151936}) {
        for (const double mass : {1.1e-3, 5e-4, 1e-5}) {
            Batch b = make_batch(4, V, 64, 1.5f, static_cast<uint32_t>(V) + 2);
            make_student_confident(b, mass);
            require_reference(b, run(b, true), 2e-3, 2e-3);
        }
    }
}

TEST_CASE("KD tail bucket: rows without a resolvable tail run upstream's arithmetic", "[kd-tail-bucket][cuda]") {
    if (!have_gpu()) SKIP("no CUDA device");
    Batch covered = make_batch(4, 512, 512, 1.0f, 3);     // K = V
    Batch confident = make_batch(4, 32000, 8, 0.05f, 4);  // Q_T < 1e-3 in every row
    confident.targets[1] = -100;
    for (Batch* b : {&covered, &confident}) {
        const Result zero = run(*b, false), tail = run(*b, true);
        REQUIRE(std::memcmp(zero.d.data(), tail.d.data(), zero.d.size() * sizeof(float)) == 0);
        // atomicAdd over row blocks: the order, so the last bit, varies between launches
        REQUIRE(std::fabs(zero.kd_loss - tail.kd_loss) <= 1e-6f * std::max(1.0f, std::fabs(zero.kd_loss)));
        for (float r : tail.ratio)
            REQUIRE(r == 0.0f);
    }
}
