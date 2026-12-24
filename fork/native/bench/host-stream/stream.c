// Host DRAM bandwidth (McCalpin's STREAM kernels: copy, scale, add, triad) for the card's ARM-host-stream row: the
// rate the cpu_training optimizer step and host-offload paths stream at. Three arrays of STREAM_MIB MiB (doubles),
// first touched by the threads that later read them, each kernel timed STREAM_REPS times; prints the best and the
// median rate per kernel in GB/s (1e9 bytes, counting each array element read or written once, as STREAM does).
// usage: stream [threads]   (default: OpenMP's default thread count). Standard C and OpenMP only.
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

static int cmp(const void* a, const void* b) {
    const double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

int main(int argc, char** argv) {
    const char* mib_env = getenv("STREAM_MIB");
    const char* reps_env = getenv("STREAM_REPS");
    const long mib = mib_env ? atol(mib_env) : 1024;
    const int reps = reps_env ? atoi(reps_env) : 10;
    if (argc > 1) omp_set_num_threads(atoi(argv[1]));
    if (mib <= 0 || reps < 2) {
        fprintf(stderr, "stream: STREAM_MIB > 0 and STREAM_REPS >= 2\n");
        return 2;
    }
    const long n = mib * 1024L * 1024L / (long)sizeof(double);
    double *a = malloc(n * sizeof(double)), *b = malloc(n * sizeof(double)), *c = malloc(n * sizeof(double));
    double* t = malloc(4 * (size_t)reps * sizeof(double));
    if (!a || !b || !c || !t) {
        fprintf(stderr, "stream: cannot allocate 3 x %ld MiB\n", mib);
        return 1;
    }
    int threads = 1;
#pragma omp parallel
    {
#pragma omp single
        threads = omp_get_num_threads();
#pragma omp for schedule(static)
        for (long i = 0; i < n; ++i) { a[i] = 1.0; b[i] = 2.0; c[i] = 0.0; }
    }
    const double s = 3.0;
    for (int r = 0; r < reps; ++r) {
        double t0 = omp_get_wtime();
#pragma omp parallel for schedule(static)
        for (long i = 0; i < n; ++i) c[i] = a[i];
        double t1 = omp_get_wtime();
#pragma omp parallel for schedule(static)
        for (long i = 0; i < n; ++i) b[i] = s * c[i];
        double t2 = omp_get_wtime();
#pragma omp parallel for schedule(static)
        for (long i = 0; i < n; ++i) c[i] = a[i] + b[i];
        double t3 = omp_get_wtime();
#pragma omp parallel for schedule(static)
        for (long i = 0; i < n; ++i) a[i] = b[i] + s * c[i];
        double t4 = omp_get_wtime();
        t[0 * reps + r] = t1 - t0;
        t[1 * reps + r] = t2 - t1;
        t[2 * reps + r] = t3 - t2;
        t[3 * reps + r] = t4 - t3;
    }
    const char* names[4] = {"copy", "scale", "add", "triad"};
    const double words[4] = {2, 2, 3, 3};
    printf("STREAM threads=%d mib=%ld reps=%d", threads, mib, reps);
    for (int k = 0; k < 4; ++k) {
        double* tk = t + k * reps;
        // the first repetition warms the pages and the threads: left out, as STREAM does
        qsort(tk + 1, (size_t)reps - 1, sizeof(double), cmp);
        const double bytes = words[k] * (double)n * sizeof(double);
        printf(" %s_best_gbs=%.1f %s_median_gbs=%.1f", names[k], bytes / tk[1] / 1e9, names[k],
               bytes / tk[1 + (reps - 1) / 2] / 1e9);
    }
    printf(" check=%.1f\n", a[n / 2]);
    free(a); free(b); free(c); free(t);
    return 0;
}
