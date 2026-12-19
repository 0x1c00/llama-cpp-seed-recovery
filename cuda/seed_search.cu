// CUDA seed search -- UNTESTED. Written without access to a GPU or nvcc;
// expect to fix compile errors and validate against the CPU version
// (tests/make_synthetic.py) before trusting any result. See cuda/README.md.
//
// Exact mode screens the first tokens with the lazy seeding-recurrence
// formula (valid for the first 227 outputs), then rechecks survivors
// with a full mt19937 stream. Score mode (--score, unknown prompt)
// counts interval hits with a full stream per thread; the 624-word
// state lives in local memory, so occupancy will be poor -- a tiled
// register/shared-memory version is the obvious next optimization.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <string>
#include <vector>
#include <cuda_runtime.h>

#define CUDA_CHECK(x)                                                        \
    do {                                                                     \
        cudaError_t err = (x);                                               \
        if (err != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                      \
                    cudaGetErrorString(err), __FILE__, __LINE__);            \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

struct Result {
    uint32_t seed;
    int score;
};

__device__ static inline uint32_t temper_dev(uint32_t y) {
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return y;
}

struct MtStreamDev {
    uint32_t mt[624];
    int idx;
    __device__ void init(uint32_t seed) {
        mt[0] = seed;
        for (int i = 1; i < 624; i++) {
            uint32_t prev = mt[i - 1];
            mt[i] = 1812433253u * (prev ^ (prev >> 30)) + (uint32_t)i;
        }
        idx = 624;
    }
    __device__ uint32_t next() {
        if (idx >= 624) {
            for (int i = 0; i < 624; i++) {
                uint32_t y = (mt[i] & 0x80000000u) |
                             (mt[(i + 1) % 624] & 0x7fffffffu);
                uint32_t x = mt[(i + 397) % 624] ^ (y >> 1);
                if (y & 1) x ^= 0x9908b0dfu;
                mt[i] = x;
            }
            idx = 0;
        }
        return temper_dev(mt[idx++]);
    }
    __device__ double next_u() {
        uint32_t out0 = next();
        uint32_t out1 = next();
        return (out1 + out0 * (1.0 / 4294967296.0)) * (1.0 / 4294967296.0);
    }
};

__global__ void search_exact_kernel(
        uint64_t start, uint64_t end, const double* lo, const double* hi,
        const uint32_t* lo_b, const uint32_t* hi_b,
        const int* check_lo, const int* check_hi,
        int n_iv, int n_screen, int i0, int offset,
        Result* results, unsigned int* counter, unsigned int cap) {
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t s = start + blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
         s < end; s += stride) {
        uint32_t seed = (uint32_t)s;
        uint32_t early[40], late[40];
        uint32_t cur = seed;
        early[0] = cur;
        int need = 2 * (i0 + n_screen - 1 + offset) + 398;
        int store_lo = 2 * (i0 + n_screen + offset);
        for (int i = 1; i <= need; i++) {
            cur = 1812433253u * (cur ^ (cur >> 30)) + (uint32_t)i;
            if (i <= store_lo) early[i] = cur;
            if (i >= 397) late[i - 397] = cur;
        }
        bool pass = true;
        for (int t = 0; t < n_screen && pass; t++) {
            int idx = i0 + t;
            int k = 2 * (idx + offset) + 1;
            uint32_t y = (early[k] & 0x80000000u) | (early[k + 1] & 0x7fffffffu);
            uint32_t x = late[k] ^ (y >> 1);
            if (y & 1) x ^= 0x9908b0dfu;
            x = temper_dev(x);
            if (check_lo[idx] && x < lo_b[idx]) pass = false;
            if (check_hi[idx] && x > hi_b[idx]) pass = false;
        }
        if (!pass) continue;
        MtStreamDev rng;
        rng.init(seed);
        for (int d = 0; d < offset; d++) rng.next_u();
        int prefix = n_iv;
        for (int i = 0; i < n_iv; i++) {
            if (i + offset < 0) continue;
            double u = rng.next_u();
            if (u < lo[i] || u >= hi[i]) { prefix = i; break; }
        }
        if (prefix == n_iv) {
            unsigned int pos = atomicAdd(counter, 1u);
            if (pos < cap) results[pos] = {seed, prefix};
        }
    }
}

__global__ void search_score_kernel(
        uint64_t start, uint64_t end, const double* lo, const double* hi,
        int i0, int m, int offset, int min_score,
        Result* results, unsigned int* counter, unsigned int cap) {
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t s = start + blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
         s < end; s += stride) {
        MtStreamDev rng;
        rng.init((uint32_t)s);
        for (int d = 0; d < offset; d++) rng.next_u();
        int hits = 0;
        for (int t = 0; t < m; t++) {
            double u = rng.next_u();
            if (u >= lo[i0 + t] && u < hi[i0 + t]) hits++;
        }
        if (hits >= min_score) {
            unsigned int pos = atomicAdd(counter, 1u);
            if (pos < cap) results[pos] = {(uint32_t)s, hits};
        }
    }
}

static std::vector<std::pair<double, double>> load_intervals(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    std::string text;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
    fclose(f);
    std::vector<std::pair<double, double>> out;
    size_t pos = 0;
    while (true) {
        size_t a = text.find("\"lo\":", pos);
        if (a == std::string::npos) break;
        size_t b = text.find("\"hi\":", a);
        if (b == std::string::npos) break;
        out.emplace_back(strtod(text.c_str() + a + 5, nullptr),
                         strtod(text.c_str() + b + 5, nullptr));
        pos = b + 5;
    }
    return out;
}

int main(int argc, char** argv) {
    bool score_mode = false;
    int offset = 0;
    int min_score = -1;
    std::vector<const char*> pos;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--score") == 0) score_mode = true;
        else if (strncmp(argv[i], "--offset=", 9) == 0) offset = atoi(argv[i] + 9);
        else if (strncmp(argv[i], "--min-score=", 12) == 0) min_score = atoi(argv[i] + 12);
        else pos.push_back(argv[i]);
    }
    if (pos.size() < 3) {
        fprintf(stderr,
            "usage: %s intervals.json start end [--score] [--offset=N] [--min-score=N]\n"
            "UNTESTED CUDA build; validate against the CPU version first.\n", argv[0]);
        return 2;
    }
    auto intervals = load_intervals(pos[0]);
    uint64_t start = strtoull(pos[1], nullptr, 10);
    uint64_t end = strtoull(pos[2], nullptr, 10);
    int n_iv = (int)intervals.size();
    int i0 = std::max(0, -offset);
    if (n_iv == 0 || start >= end || end > 4294967296ull) {
        fprintf(stderr, "bad intervals or range\n");
        return 2;
    }

    std::vector<double> lo(n_iv), hi(n_iv);
    std::vector<uint32_t> lo_b(n_iv), hi_b(n_iv);
    std::vector<int> check_lo(n_iv), check_hi(n_iv);
    for (int i = 0; i < n_iv; i++) {
        lo[i] = intervals[i].first;
        hi[i] = intervals[i].second;
        double prod = lo[i] * 4294967296.0;
        lo_b[i] = prod <= 1.0 ? 0u : (uint32_t)prod - 1u;
        check_lo[i] = (lo[i] > 0.0 && lo_b[i] > 0) ? 1 : 0;
        hi_b[i] = (uint32_t)(hi[i] * 4294967296.0) + 1u;
        check_hi[i] = (hi[i] < 1.0 && hi_b[i] != 0u && hi_b[i] != 0xffffffffu) ? 1 : 0;
    }
    int n_screen = 0;
    double prod = 1.0;
    while (i0 + n_screen < n_iv && n_screen < 12) {
        double w = hi[i0 + n_screen] - lo[i0 + n_screen];
        prod *= w > 1e-9 ? w : 1e-9;
        n_screen++;
        if (n_screen >= 2 && prod < 0.001) break;
    }
    int m = std::min(n_iv - i0, 512);
    if (score_mode && min_score < 0) {
        double mean = 0, var = 0;
        for (int t = 0; t < m; t++) {
            double w = hi[i0 + t] - lo[i0 + t];
            mean += w;
            var += w * (1 - w);
        }
        min_score = (int)ceil(mean + 5 * sqrt(var));
        printf("score mode: min_score=%d (chance mean %.1f, sd %.1f)\n",
               min_score, mean, sqrt(var));
    }

    double *d_lo, *d_hi;
    uint32_t *d_lo_b, *d_hi_b;
    int *d_check_lo, *d_check_hi;
    Result* d_results;
    unsigned int* d_counter;
    const unsigned int cap = 1u << 20;
    CUDA_CHECK(cudaMalloc(&d_lo, n_iv * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_hi, n_iv * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_lo_b, n_iv * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_hi_b, n_iv * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_check_lo, n_iv * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_check_hi, n_iv * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_results, cap * sizeof(Result)));
    CUDA_CHECK(cudaMalloc(&d_counter, sizeof(unsigned int)));
    CUDA_CHECK(cudaMemcpy(d_lo, lo.data(), n_iv * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hi, hi.data(), n_iv * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lo_b, lo_b.data(), n_iv * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hi_b, hi_b.data(), n_iv * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_check_lo, check_lo.data(), n_iv * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_check_hi, check_hi.data(), n_iv * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_counter, 0, sizeof(unsigned int)));

    int blocks = 1024, threads = 256;
    if (score_mode) {
        search_score_kernel<<<blocks, threads>>>(
            start, end, d_lo, d_hi, i0, m, offset, min_score,
            d_results, d_counter, cap);
    } else {
        search_exact_kernel<<<blocks, threads>>>(
            start, end, d_lo, d_hi, d_lo_b, d_hi_b, d_check_lo, d_check_hi,
            n_iv, n_screen, i0, offset, d_results, d_counter, cap);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    unsigned int count = 0;
    CUDA_CHECK(cudaMemcpy(&count, d_counter, sizeof(unsigned int),
                          cudaMemcpyDeviceToHost));
    unsigned int kept = std::min(count, cap);
    std::vector<Result> results(kept);
    if (kept)
        CUDA_CHECK(cudaMemcpy(results.data(), d_results, kept * sizeof(Result),
                              cudaMemcpyDeviceToHost));
    std::sort(results.begin(), results.end(),
              [](const Result& a, const Result& b) { return a.score > b.score; });
    printf("%u candidates (%u kept)\n", count, kept);
    for (unsigned int i = 0; i < std::min<unsigned int>(kept, 20); i++)
        printf("  seed=%u score=%d\n", results[i].seed, results[i].score);
    return 0;
}
