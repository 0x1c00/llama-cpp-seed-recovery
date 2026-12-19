// Brute-force llama.cpp sampling seeds against reconstructed token intervals.
//
// Model (validated on llama.cpp b13489 + libstdc++): each generated token
// consumes exactly two std::mt19937 outputs; the uniform variate is
// u = (out[2i+1] + out[2i] / 2^32) / 2^32, i.e. generate_canonical<double>
// feeding std::discrete_distribution. A seed matches iff every u_i falls
// inside token i's cumulative-probability interval [lo, hi).
//
// Speed trick: output k of mt19937 only needs seeded state words up to
// mt[k+397], so we generate the seeding recurrence lazily and stop as
// soon as a token misses. Most seeds die on token 0 after ~399 steps
// instead of the full 624-word init + 624-word twist std::mt19937 does.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

struct Interval { double lo, hi; };

static std::vector<Interval> load_intervals(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    std::string s;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    fclose(f);
    std::vector<Interval> out;
    size_t pos = 0;
    while (true) {
        size_t a = s.find("\"lo\":", pos);
        if (a == std::string::npos) break;
        size_t b = s.find("\"hi\":", a);
        if (b == std::string::npos) break;
        Interval iv;
        iv.lo = strtod(s.c_str() + a + 5, nullptr);
        iv.hi = strtod(s.c_str() + b + 5, nullptr);
        out.push_back(iv);
        pos = b + 5;
    }
    return out;
}

static inline uint32_t temper(uint32_t y) {
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return y;
}

// Proper std::mt19937 stream. The lazy seeding-recurrence shortcut used
// by the SIMD screeners is only valid for the first 227 outputs (the
// first twist reads mt[k+397] from the seeded state); beyond that the
// twist feeds on already-twisted words. Exact rechecks and scalar
// scoring therefore use this full stream, correct for any length.
struct MtStream {
    uint32_t mt[624];
    int idx;
    explicit MtStream(uint32_t seed) : idx(624) {
        mt[0] = seed;
        for (int i = 1; i < 624; i++) {
            uint32_t prev = mt[i - 1];
            mt[i] = 1812433253u * (prev ^ (prev >> 30)) + (uint32_t)i;
        }
    }
    void twist() {
        for (int i = 0; i < 624; i++) {
            uint32_t y = (mt[i] & 0x80000000u) |
                         (mt[(i + 1) % 624] & 0x7fffffffu);
            uint32_t x = mt[(i + 397) % 624] ^ (y >> 1);
            if (y & 1) x ^= 0x9908b0dfu;
            mt[i] = x;
        }
        idx = 0;
    }
    uint32_t next() {
        if (idx >= 624) twist();
        return temper(mt[idx++]);
    }
    double next_u() {  // one token draw: two outputs, second decides
        uint32_t out0 = next();
        uint32_t out1 = next();
        return (out1 + out0 * (1.0 / 4294967296.0)) * (1.0 / 4294967296.0);
    }
};

// Returns number of leading tokens matched (== intervals.size() on full hit).
// offset shifts which PRNG draw each token is checked against (token i uses
// draw i+offset), absorbing a token gained/lost to re-tokenization.
static inline int match_prefix(uint32_t seed, const Interval* iv, int n_iv, int offset = 0) {
    MtStream rng(seed);
    for (int d = 0; d < offset; d++) rng.next_u();
    for (int i = 0; i < n_iv; i++) {
        if (i + offset < 0) continue;  // no draw exists; carries no info
        double u = rng.next_u();
        if (u < iv[i].lo || u >= iv[i].hi) return i;
    }
    return n_iv;
}

// ---------------------------------------------------------------------------
// Screening backends. Each screens a batch of consecutive seeds against the
// first few intervals using only the deciding (second) mt19937 output per
// token, with bounds widened by 1 ulp so there are no false negatives.
// Survivors are rechecked exactly with match_prefix().
//   AVX-512: 32 seeds/batch   AVX2: 16   NEON: 8   scalar: 1
// (two interleaved SIMD batches per call; see below)
// On GCC/Clang x86-64 the SIMD functions carry target attributes and are
// selected at runtime, so one binary runs everywhere. On MSVC the backend
// is chosen at compile time (/arch:AVX2 or /arch:AVX512).
// ---------------------------------------------------------------------------
#if defined(__x86_64__) || defined(_M_X64)
#define SEED_X86 1
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
#define TARGET_AVX2 __attribute__((target("avx2")))
#define TARGET_AVX512 __attribute__((target("avx512f,avx512bw")))
#define SEED_RUNTIME_DISPATCH 1
#else
#define TARGET_AVX2
#define TARGET_AVX512
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#define SEED_ARM64 1
#include <arm_neon.h>
#endif

enum class Backend { Scalar, AVX2, AVX512, NEON };

static const char* backend_name(Backend b) {
    switch (b) {
        case Backend::AVX512: return "avx512";
        case Backend::AVX2:   return "avx2";
        case Backend::NEON:   return "neon";
        default:              return "scalar";
    }
}

static bool backend_available(Backend b) {
    switch (b) {
        case Backend::Scalar: return true;
#if defined(SEED_X86) && defined(SEED_RUNTIME_DISPATCH)
        case Backend::AVX2:   return __builtin_cpu_supports("avx2");
        case Backend::AVX512: return __builtin_cpu_supports("avx512f") &&
                                     __builtin_cpu_supports("avx512bw");
        case Backend::NEON:   return false;
#elif defined(SEED_X86)
        case Backend::AVX2:
#ifdef __AVX2__
            return true;
#else
            return false;
#endif
        case Backend::AVX512:
#ifdef __AVX512F__
            return true;
#else
            return false;
#endif
        case Backend::NEON:   return false;
#elif defined(SEED_ARM64)
        case Backend::NEON:   return true;
        default:              return false;
#else
        default:              return false;
#endif
    }
    return false;
}

static Backend detect_backend() {
    if (backend_available(Backend::AVX512)) return Backend::AVX512;
    if (backend_available(Backend::AVX2))   return Backend::AVX2;
    if (backend_available(Backend::NEON))   return Backend::NEON;
    return Backend::Scalar;
}

// Widened integer bounds for the deciding output x (u ~= x / 2^32):
// pass iff lo_b <= x <= hi_b. No false negatives vs the exact check.
static inline void widened_bounds(const Interval& iv, uint32_t& lo_b, uint32_t& hi_b,
                                  bool& check_lo, bool& check_hi) {
    check_lo = iv.lo > 0.0;
    check_hi = iv.hi < 1.0;
    double prod = iv.lo * 4294967296.0;
    lo_b = prod <= 1.0 ? 0u : (uint32_t)prod - 1u;
    if (lo_b == 0) check_lo = false;
    hi_b = (uint32_t)(iv.hi * 4294967296.0) + 1u;
    if (hi_b == 0u || hi_b == 0xffffffffu) check_hi = false;
}

#if defined(SEED_X86)
// Exact screening: CHAINS interleaved SIMD batches per call. The seeding
// recurrence is a serial dependency chain (multiply latency bound), so
// running several chains in lockstep hides latency. CHAINS is selectable
// at runtime via SEED_SEARCH_CHAINS (1/2/4/8) for benchmarking.
template <int CHAINS>
TARGET_AVX2
static void screen_avx2_impl(uint32_t seed0, const Interval* iv, int n_iv, int offset,
                             uint32_t* masks) {
    int i0 = std::max(0, -offset);
    int n_screen = 0;
    double prod = 1.0;
    while (i0 + n_screen < n_iv && n_screen < 12) {
        double w = iv[i0 + n_screen].hi - iv[i0 + n_screen].lo;
        prod *= w > 1e-9 ? w : 1e-9;
        n_screen++;
        if (n_screen >= 2 && prod < 0.001) break;
    }
    if (n_screen <= 0) { for (int b = 0; b < CHAINS; b++) masks[b] = 0xff; return; }
    __m256i mtv[CHAINS][80];  // slots: 0..36 early, 40.. late (i-397+40)
    __m256i cur[CHAINS];
    for (int b = 0; b < CHAINS; b++) {
        uint32_t s0 = seed0 + 8 * b;
        cur[b] = _mm256_setr_epi32((int)s0, (int)(s0 + 1), (int)(s0 + 2), (int)(s0 + 3),
                                   (int)(s0 + 4), (int)(s0 + 5), (int)(s0 + 6), (int)(s0 + 7));
        mtv[b][0] = cur[b];
    }
    const __m256i mul = _mm256_set1_epi32(1812433253);
    int need = 2 * (i0 + n_screen - 1 + offset) + 398;
    int store_lo = 2 * (i0 + n_screen + offset);
#define STEP_AVX2(STORE, IDX)                                                     \
    do {                                                                     \
        __m256i add = _mm256_set1_epi32(i);                                  \
        for (int b = 0; b < CHAINS; b++) {                                   \
            cur[b] = _mm256_add_epi32(                                       \
                _mm256_mullo_epi32(mul, _mm256_xor_si256(                    \
                    cur[b], _mm256_srli_epi32(cur[b], 30))), add);           \
            if (STORE) mtv[b][IDX] = cur[b];                                   \
        }                                                                    \
    } while (0)
    int i = 1;
    for (; i <= std::min(need, store_lo); i++) STEP_AVX2(true, i);
    for (; i <= std::min(need, 396); i++) STEP_AVX2(false, 0);
    for (; i <= need; i++) STEP_AVX2(true, i - 397 + 40);
#undef STEP_AVX2
    const __m256i sign = _mm256_set1_epi32((int)0x80000000u);
    __m256i pass[CHAINS];
    for (int b = 0; b < CHAINS; b++) pass[b] = _mm256_set1_epi32(-1);
    for (int t = 0; t < n_screen; t++) {
        int idx = i0 + t;
        int k = 2 * (idx + offset) + 1;
        uint32_t lo_b, hi_b; bool check_lo, check_hi;
        widened_bounds(iv[idx], lo_b, hi_b, check_lo, check_hi);
        bool any = false;
        for (int b = 0; b < CHAINS; b++) {
            __m256i y = _mm256_or_si256(_mm256_and_si256(mtv[b][k], sign),
                                        _mm256_andnot_si256(sign, mtv[b][k + 1]));
            __m256i x = _mm256_xor_si256(mtv[b][k + 40], _mm256_srli_epi32(y, 1));
            __m256i mask = _mm256_sub_epi32(_mm256_setzero_si256(),
                                            _mm256_and_si256(y, _mm256_set1_epi32(1)));
            x = _mm256_xor_si256(x, _mm256_and_si256(mask, _mm256_set1_epi32((int)0x9908b0dfu)));
            x = _mm256_xor_si256(x, _mm256_srli_epi32(x, 11));
            x = _mm256_xor_si256(x, _mm256_and_si256(_mm256_slli_epi32(x, 7),
                                                     _mm256_set1_epi32((int)0x9d2c5680u)));
            x = _mm256_xor_si256(x, _mm256_and_si256(_mm256_slli_epi32(x, 15),
                                                     _mm256_set1_epi32((int)0xefc60000u)));
            x = _mm256_xor_si256(x, _mm256_srli_epi32(x, 18));
            __m256i xs = _mm256_xor_si256(x, sign);
            if (check_lo)
                pass[b] = _mm256_and_si256(pass[b], _mm256_cmpgt_epi32(
                    xs, _mm256_set1_epi32((int)(lo_b ^ 0x80000000u) - 1)));
            if (check_hi)
                pass[b] = _mm256_and_si256(pass[b], _mm256_cmpgt_epi32(
                    _mm256_set1_epi32((int)(hi_b ^ 0x80000000u) + 1), xs));
            masks[b] = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(pass[b]));
            if (masks[b]) any = true;
        }
        if (!any) return;
    }
}

template <int CHAINS>
TARGET_AVX512
static void screen_avx512_impl(uint32_t seed0, const Interval* iv, int n_iv, int offset,
                               uint32_t* masks) {
    int i0 = std::max(0, -offset);
    int n_screen = 0;
    double prod = 1.0;
    while (i0 + n_screen < n_iv && n_screen < 12) {
        double w = iv[i0 + n_screen].hi - iv[i0 + n_screen].lo;
        prod *= w > 1e-9 ? w : 1e-9;
        n_screen++;
        if (n_screen >= 2 && prod < 0.001) break;
    }
    if (n_screen <= 0) { for (int b = 0; b < CHAINS; b++) masks[b] = 0xffff; return; }
    __m512i mtv[CHAINS][80];
    __m512i cur[CHAINS];
    for (int b = 0; b < CHAINS; b++) {
        uint32_t s0 = seed0 + 16 * b;
        cur[b] = _mm512_setr_epi32(
            (int)s0, (int)(s0 + 1), (int)(s0 + 2), (int)(s0 + 3),
            (int)(s0 + 4), (int)(s0 + 5), (int)(s0 + 6), (int)(s0 + 7),
            (int)(s0 + 8), (int)(s0 + 9), (int)(s0 + 10), (int)(s0 + 11),
            (int)(s0 + 12), (int)(s0 + 13), (int)(s0 + 14), (int)(s0 + 15));
        mtv[b][0] = cur[b];
    }
    const __m512i mul = _mm512_set1_epi32(1812433253);
    int need = 2 * (i0 + n_screen - 1 + offset) + 398;
    int store_lo = 2 * (i0 + n_screen + offset);
#define STEP_AVX512(STORE, IDX)                                                   \
    do {                                                                     \
        __m512i add = _mm512_set1_epi32(i);                                  \
        for (int b = 0; b < CHAINS; b++) {                                   \
            cur[b] = _mm512_add_epi32(                                       \
                _mm512_mullo_epi32(mul, _mm512_xor_si512(                    \
                    cur[b], _mm512_srli_epi32(cur[b], 30))), add);           \
            if (STORE) mtv[b][IDX] = cur[b];                                   \
        }                                                                    \
    } while (0)
    int i = 1;
    for (; i <= std::min(need, store_lo); i++) STEP_AVX512(true, i);
    for (; i <= std::min(need, 396); i++) STEP_AVX512(false, 0);
    for (; i <= need; i++) STEP_AVX512(true, i - 397 + 40);
#undef STEP_AVX512
    const __m512i sign = _mm512_set1_epi32((int)0x80000000u);
    __mmask16 pass[CHAINS];
    for (int b = 0; b < CHAINS; b++) pass[b] = 0xffff;
    for (int t = 0; t < n_screen; t++) {
        int idx = i0 + t;
        int k = 2 * (idx + offset) + 1;
        uint32_t lo_b, hi_b; bool check_lo, check_hi;
        widened_bounds(iv[idx], lo_b, hi_b, check_lo, check_hi);
        bool any = false;
        for (int b = 0; b < CHAINS; b++) {
            __m512i y = _mm512_or_si512(_mm512_and_si512(mtv[b][k], sign),
                                        _mm512_andnot_si512(sign, mtv[b][k + 1]));
            __m512i x = _mm512_xor_si512(mtv[b][k + 40], _mm512_srli_epi32(y, 1));
            __m512i mask = _mm512_sub_epi32(_mm512_setzero_si512(),
                                            _mm512_and_si512(y, _mm512_set1_epi32(1)));
            x = _mm512_xor_si512(x, _mm512_and_si512(mask, _mm512_set1_epi32((int)0x9908b0dfu)));
            x = _mm512_xor_si512(x, _mm512_srli_epi32(x, 11));
            x = _mm512_xor_si512(x, _mm512_and_si512(_mm512_slli_epi32(x, 7),
                                                     _mm512_set1_epi32((int)0x9d2c5680u)));
            x = _mm512_xor_si512(x, _mm512_and_si512(_mm512_slli_epi32(x, 15),
                                                     _mm512_set1_epi32((int)0xefc60000u)));
            x = _mm512_xor_si512(x, _mm512_srli_epi32(x, 18));
            if (check_lo)
                pass[b] &= _mm512_cmpge_epu32_mask(x, _mm512_set1_epi32((int)lo_b));
            if (check_hi)
                pass[b] &= _mm512_cmple_epu32_mask(x, _mm512_set1_epi32((int)hi_b));
            masks[b] = pass[b];
            if (pass[b]) any = true;
        }
        if (!any) return;
    }
}

// Score mode (unknown prompt): count interval hits over up to 512 tokens
// instead of requiring an exact prefix match. Intervals reconstructed
// under a wrong/empty prompt are approximate, so the true seed shows up
// as a statistical outlier rather than a perfect match.
TARGET_AVX2
static void score8_avx2(uint32_t seed0, const Interval* iv, int n_iv, int offset,
                        int* scores) {
    int i0 = std::max(0, -offset);
    int m = std::min(n_iv - i0, 512);
    if (m <= 0) { for (int j = 0; j < 8; j++) scores[j] = 0; return; }
    thread_local __m256i S[624];
    __m256i cur = _mm256_setr_epi32((int)seed0, (int)(seed0 + 1), (int)(seed0 + 2),
                                    (int)(seed0 + 3), (int)(seed0 + 4), (int)(seed0 + 5),
                                    (int)(seed0 + 6), (int)(seed0 + 7));
    S[0] = cur;
    const __m256i mul = _mm256_set1_epi32(1812433253);
    for (int i = 1; i < 624; i++) {
        cur = _mm256_add_epi32(
            _mm256_mullo_epi32(mul, _mm256_xor_si256(cur, _mm256_srli_epi32(cur, 30))),
            _mm256_set1_epi32(i));
        S[i] = cur;
    }
    const __m256i sign = _mm256_set1_epi32((int)0x80000000u);
    const __m256i ones = _mm256_set1_epi32(1);
    __m256i cnt = _mm256_setzero_si256();
    int d0 = std::max(offset, 0);
    for (int gen = 0; gen < 2; gen++) {
        // twist in place: S becomes this generation's state
        for (int i = 0; i < 624; i++) {
            __m256i next = (i < 623) ? S[i + 1] : S[0];
            __m256i y = _mm256_or_si256(_mm256_and_si256(S[i], sign),
                                        _mm256_andnot_si256(sign, next));
            __m256i base = (i <= 226) ? S[i + 397] : S[(i + 397) % 624];
            __m256i x = _mm256_xor_si256(base, _mm256_srli_epi32(y, 1));
            __m256i mask = _mm256_sub_epi32(_mm256_setzero_si256(),
                                            _mm256_and_si256(y, ones));
            S[i] = _mm256_xor_si256(x, _mm256_and_si256(
                mask, _mm256_set1_epi32((int)0x9908b0dfu)));
        }
        for (int t = 0; t < m; t++) {
            int out_idx = 2 * (d0 + t) + 1 - gen * 624;
            if (out_idx < 0 || out_idx >= 624) continue;
            __m256i x = S[out_idx];
            x = _mm256_xor_si256(x, _mm256_srli_epi32(x, 11));
            x = _mm256_xor_si256(x, _mm256_and_si256(_mm256_slli_epi32(x, 7),
                                                     _mm256_set1_epi32((int)0x9d2c5680u)));
            x = _mm256_xor_si256(x, _mm256_and_si256(_mm256_slli_epi32(x, 15),
                                                     _mm256_set1_epi32((int)0xefc60000u)));
            x = _mm256_xor_si256(x, _mm256_srli_epi32(x, 18));
            __m256i xs = _mm256_xor_si256(x, sign);
            uint32_t lo_b, hi_b; bool check_lo, check_hi;
            widened_bounds(iv[i0 + t], lo_b, hi_b, check_lo, check_hi);
            __m256i pass = _mm256_set1_epi32(-1);
            if (check_lo)
                pass = _mm256_and_si256(pass, _mm256_cmpgt_epi32(
                    xs, _mm256_set1_epi32((int)(lo_b ^ 0x80000000u) - 1)));
            if (check_hi)
                pass = _mm256_and_si256(pass, _mm256_cmpgt_epi32(
                    _mm256_set1_epi32((int)(hi_b ^ 0x80000000u) + 1), xs));
            cnt = _mm256_add_epi32(cnt, _mm256_and_si256(pass, ones));
        }
        if (2 * (d0 + m - 1) + 1 < 624) break;
    }
    _mm256_storeu_si256((__m256i*)scores, cnt);
}

TARGET_AVX512
static void score16_avx512(uint32_t seed0, const Interval* iv, int n_iv, int offset,
                           int* scores) {
    int i0 = std::max(0, -offset);
    int m = std::min(n_iv - i0, 512);
    if (m <= 0) { for (int j = 0; j < 16; j++) scores[j] = 0; return; }
    thread_local __m512i S[624];
    __m512i cur = _mm512_setr_epi32(
        (int)seed0, (int)(seed0 + 1), (int)(seed0 + 2), (int)(seed0 + 3),
        (int)(seed0 + 4), (int)(seed0 + 5), (int)(seed0 + 6), (int)(seed0 + 7),
        (int)(seed0 + 8), (int)(seed0 + 9), (int)(seed0 + 10), (int)(seed0 + 11),
        (int)(seed0 + 12), (int)(seed0 + 13), (int)(seed0 + 14), (int)(seed0 + 15));
    S[0] = cur;
    const __m512i mul = _mm512_set1_epi32(1812433253);
    for (int i = 1; i < 624; i++) {
        cur = _mm512_add_epi32(
            _mm512_mullo_epi32(mul, _mm512_xor_si512(cur, _mm512_srli_epi32(cur, 30))),
            _mm512_set1_epi32(i));
        S[i] = cur;
    }
    const __m512i sign = _mm512_set1_epi32((int)0x80000000u);
    __m512i cnt = _mm512_setzero_si512();
    int d0 = std::max(offset, 0);
    for (int gen = 0; gen < 2; gen++) {
        for (int i = 0; i < 624; i++) {
            __m512i next = (i < 623) ? S[i + 1] : S[0];
            __m512i y = _mm512_or_si512(_mm512_and_si512(S[i], sign),
                                        _mm512_andnot_si512(sign, next));
            __m512i base = (i <= 226) ? S[i + 397] : S[(i + 397) % 624];
            __m512i x = _mm512_xor_si512(base, _mm512_srli_epi32(y, 1));
            __m512i mask = _mm512_sub_epi32(_mm512_setzero_si512(),
                                            _mm512_and_si512(y, _mm512_set1_epi32(1)));
            S[i] = _mm512_xor_si512(x, _mm512_and_si512(
                mask, _mm512_set1_epi32((int)0x9908b0dfu)));
        }
        for (int t = 0; t < m; t++) {
            int out_idx = 2 * (d0 + t) + 1 - gen * 624;
            if (out_idx < 0 || out_idx >= 624) continue;
            __m512i x = S[out_idx];
            x = _mm512_xor_si512(x, _mm512_srli_epi32(x, 11));
            x = _mm512_xor_si512(x, _mm512_and_si512(_mm512_slli_epi32(x, 7),
                                                     _mm512_set1_epi32((int)0x9d2c5680u)));
            x = _mm512_xor_si512(x, _mm512_and_si512(_mm512_slli_epi32(x, 15),
                                                     _mm512_set1_epi32((int)0xefc60000u)));
            x = _mm512_xor_si512(x, _mm512_srli_epi32(x, 18));
            uint32_t lo_b, hi_b; bool check_lo, check_hi;
            widened_bounds(iv[i0 + t], lo_b, hi_b, check_lo, check_hi);
            __mmask16 pass = 0xffff;
            if (check_lo)
                pass &= _mm512_cmpge_epu32_mask(x, _mm512_set1_epi32((int)lo_b));
            if (check_hi)
                pass &= _mm512_cmple_epu32_mask(x, _mm512_set1_epi32((int)hi_b));
            cnt = _mm512_add_epi32(cnt, _mm512_maskz_mov_epi32(pass, _mm512_set1_epi32(1)));
        }
        if (2 * (d0 + m - 1) + 1 < 624) break;
    }
    _mm512_storeu_si512(scores, cnt);
}
#endif  // SEED_X86

#if defined(SEED_ARM64)
template <int CHAINS>
static void screen_neon_impl(uint32_t seed0, const Interval* iv, int n_iv, int offset,
                             uint32_t* masks) {
    int i0 = std::max(0, -offset);
    int n_screen = 0;
    double prod = 1.0;
    while (i0 + n_screen < n_iv && n_screen < 12) {
        double w = iv[i0 + n_screen].hi - iv[i0 + n_screen].lo;
        prod *= w > 1e-9 ? w : 1e-9;
        n_screen++;
        if (n_screen >= 2 && prod < 0.001) break;
    }
    if (n_screen <= 0) { for (int b = 0; b < CHAINS; b++) masks[b] = 0xf; return; }
    uint32x4_t mtv[CHAINS][80];
    uint32x4_t cur[CHAINS];
    for (int b = 0; b < CHAINS; b++) {
        uint32_t seeds[4] = {seed0 + 4 * b, seed0 + 4 * b + 1,
                             seed0 + 4 * b + 2, seed0 + 4 * b + 3};
        cur[b] = vld1q_u32(seeds);
        mtv[b][0] = cur[b];
    }
    const uint32x4_t mul = vdupq_n_u32(1812433253u);
    int need = 2 * (i0 + n_screen - 1 + offset) + 398;
    int store_lo = 2 * (i0 + n_screen + offset);
#define STEP_NEON(STORE, IDX)                                                     \
    do {                                                                     \
        for (int b = 0; b < CHAINS; b++) {                                   \
            cur[b] = vaddq_u32(vmulq_u32(mul, veorq_u32(                    \
                                   cur[b], vshrq_n_u32(cur[b], 30))),       \
                               vdupq_n_u32((uint32_t)i));                   \
            if (STORE) mtv[b][IDX] = cur[b];                                   \
        }                                                                    \
    } while (0)
    int i = 1;
    for (; i <= std::min(need, store_lo); i++) STEP_NEON(true, i);
    for (; i <= std::min(need, 396); i++) STEP_NEON(false, 0);
    for (; i <= need; i++) STEP_NEON(true, i - 397 + 40);
#undef STEP_NEON
    uint32x4_t pass[CHAINS];
    for (int b = 0; b < CHAINS; b++) pass[b] = vdupq_n_u32(0xffffffffu);
    for (int t = 0; t < n_screen; t++) {
        int idx = i0 + t;
        int k = 2 * (idx + offset) + 1;
        uint32_t lo_b, hi_b; bool check_lo, check_hi;
        widened_bounds(iv[idx], lo_b, hi_b, check_lo, check_hi);
        bool any = false;
        for (int b = 0; b < CHAINS; b++) {
            uint32x4_t y = vorrq_u32(vandq_u32(mtv[b][k], vdupq_n_u32(0x80000000u)),
                                     vandq_u32(mtv[b][k + 1], vdupq_n_u32(0x7fffffffu)));
            uint32x4_t x = veorq_u32(mtv[b][k + 40], vshrq_n_u32(y, 1));
            uint32x4_t mask = vsubq_u32(vdupq_n_u32(0), vandq_u32(y, vdupq_n_u32(1)));
            x = veorq_u32(x, vandq_u32(mask, vdupq_n_u32(0x9908b0dfu)));
            x = veorq_u32(x, vshrq_n_u32(x, 11));
            x = veorq_u32(x, vandq_u32(vshlq_n_u32(x, 7), vdupq_n_u32(0x9d2c5680u)));
            x = veorq_u32(x, vandq_u32(vshlq_n_u32(x, 15), vdupq_n_u32(0xefc60000u)));
            x = veorq_u32(x, vshrq_n_u32(x, 18));
            if (check_lo) pass[b] = vandq_u32(pass[b], vcgeq_u32(x, vdupq_n_u32(lo_b)));
            if (check_hi) pass[b] = vandq_u32(pass[b], vcleq_u32(x, vdupq_n_u32(hi_b)));
            uint32_t lanes[4];
            vst1q_u32(lanes, pass[b]);
            masks[b] = 0;
            for (int lane = 0; lane < 4; lane++)
                if (lanes[lane]) masks[b] |= 1u << lane;
            if (masks[b]) any = true;
        }
        if (!any) return;
    }
}

static void score4_neon(uint32_t seed0, const Interval* iv, int n_iv, int offset,
                        int* scores) {
    int i0 = std::max(0, -offset);
    int m = std::min(n_iv - i0, 512);
    if (m <= 0) { for (int j = 0; j < 4; j++) scores[j] = 0; return; }
    thread_local uint32x4_t S[624];
    uint32_t seeds[4] = {seed0, seed0 + 1, seed0 + 2, seed0 + 3};
    uint32x4_t cur = vld1q_u32(seeds);
    S[0] = cur;
    const uint32x4_t mul = vdupq_n_u32(1812433253u);
    for (int i = 1; i < 624; i++) {
        cur = vaddq_u32(vmulq_u32(mul, veorq_u32(cur, vshrq_n_u32(cur, 30))),
                        vdupq_n_u32((uint32_t)i));
        S[i] = cur;
    }
    uint32x4_t cnt = vdupq_n_u32(0);
    int d0 = std::max(offset, 0);
    for (int gen = 0; gen < 2; gen++) {
        for (int i = 0; i < 624; i++) {
            uint32x4_t next = (i < 623) ? S[i + 1] : S[0];
            uint32x4_t y = vorrq_u32(vandq_u32(S[i], vdupq_n_u32(0x80000000u)),
                                     vandq_u32(next, vdupq_n_u32(0x7fffffffu)));
            uint32x4_t base = (i <= 226) ? S[i + 397] : S[(i + 397) % 624];
            uint32x4_t x = veorq_u32(base, vshrq_n_u32(y, 1));
            uint32x4_t mask = vsubq_u32(vdupq_n_u32(0), vandq_u32(y, vdupq_n_u32(1)));
            S[i] = veorq_u32(x, vandq_u32(mask, vdupq_n_u32(0x9908b0dfu)));
        }
        for (int t = 0; t < m; t++) {
            int out_idx = 2 * (d0 + t) + 1 - gen * 624;
            if (out_idx < 0 || out_idx >= 624) continue;
            uint32x4_t x = S[out_idx];
            x = veorq_u32(x, vshrq_n_u32(x, 11));
            x = veorq_u32(x, vandq_u32(vshlq_n_u32(x, 7), vdupq_n_u32(0x9d2c5680u)));
            x = veorq_u32(x, vandq_u32(vshlq_n_u32(x, 15), vdupq_n_u32(0xefc60000u)));
            x = veorq_u32(x, vshrq_n_u32(x, 18));
            uint32_t lo_b, hi_b; bool check_lo, check_hi;
            widened_bounds(iv[i0 + t], lo_b, hi_b, check_lo, check_hi);
            uint32x4_t pass = vdupq_n_u32(0xffffffffu);
            if (check_lo) pass = vandq_u32(pass, vcgeq_u32(x, vdupq_n_u32(lo_b)));
            if (check_hi) pass = vandq_u32(pass, vcleq_u32(x, vdupq_n_u32(hi_b)));
            cnt = vaddq_u32(cnt, vandq_u32(pass, vdupq_n_u32(1)));
        }
        if (2 * (d0 + m - 1) + 1 < 624) break;
    }
    vst1q_u32((uint32_t*)scores, cnt);
}
#endif  // SEED_ARM64

// Scalar score for one seed (exact u, no widening).
static int score_seed(uint32_t seed, const Interval* iv, int n_iv, int offset) {
    int i0 = std::max(0, -offset);
    int m = std::min(n_iv - i0, 512);
    MtStream rng(seed);
    for (int d = 0; d < offset; d++) rng.next_u();
    int hits = 0;
    for (int t = 0; t < m; t++) {
        double u = rng.next_u();
        if (u >= iv[i0 + t].lo && u < iv[i0 + t].hi) hits++;
    }
    return hits;
}

static int selftest() {
    const uint32_t seeds[] = {0u, 1u, 42u, 12345u, 4000000000u, 4294967295u};
    // Interval trick: u in [0,1) always matches; instead directly compare
    // the raw output stream by matching against a degenerate check here.
    for (uint32_t seed : seeds) {
        std::mt19937 rng(seed);
        uint32_t mt[1024];
        mt[0] = seed;
        for (int i = 1; i < 600; i++) {
            uint32_t prev = mt[i - 1];
            mt[i] = 1812433253u * (prev ^ (prev >> 30)) + (uint32_t)i;
        }
        for (int k = 0; k < 100; k++) {
            uint32_t y = (mt[k] & 0x80000000u) | (mt[k + 1] & 0x7fffffffu);
            uint32_t x = mt[k + 397] ^ (y >> 1);
            if (y & 1) x ^= 0x9908b0dfu;
            uint32_t mine = temper(x);
            uint32_t ref = rng();
            if (mine != ref) {
                printf("SELFTEST FAIL seed=%u k=%d mine=%u ref=%u\n", seed, k, mine, ref);
                return 1;
            }
        }
    }
    for (uint32_t seed : seeds) {
        std::mt19937 ref(seed);
        MtStream mine(seed);
        for (int k = 0; k < 2000; k++) {
            if (mine.next() != ref()) {
                printf("SELFTEST FAIL long-stream seed=%u k=%d\n", seed, k);
                return 1;
            }
        }
    }
    printf("selftest ok: mt19937 stream == std::mt19937 (%zu seeds x 2000 outputs)\n",
           sizeof(seeds) / sizeof(seeds[0]));
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && strcmp(argv[1], "--selftest") == 0) return selftest();
    bool score_mode = false;
    double widen = 0.0;
    const char* profile = "default";
    {
        int w = 1;
        for (int r = 1; r < argc; r++) {
            if (strcmp(argv[r], "--score") == 0) score_mode = true;
            else if (strncmp(argv[r], "--profile=", 10) == 0) profile = argv[r] + 10;
            else if (strcmp(argv[r], "--profile") == 0 && r + 1 < argc) profile = argv[++r];
            else if (strncmp(argv[r], "--widen=", 8) == 0) widen = atof(argv[r] + 8);
            else if (strcmp(argv[r], "--widen") == 0 && r + 1 < argc) widen = atof(argv[++r]);
            else argv[w++] = argv[r];
        }
        argc = w;
    }
    int profile_chains;
    if (strcmp(profile, "conservative") == 0) profile_chains = 2;
    else if (strcmp(profile, "default") == 0) profile_chains = 8;
    else if (strcmp(profile, "extreme") == 0) profile_chains = 16;
    else {
        fprintf(stderr, "unknown --profile=%s (conservative|default|extreme)\n", profile);
        return 2;
    }
    if (argc < 4 || strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0) {
        fprintf(stderr,
            "usage: %s intervals.json start end [threads] [report_prefix] [offset] [--score]\n"
            "  --profile=conservative|default|extreme (default: default)\n"
            "             conservative: 2 SIMD chains, half the threads (cool/quiet)\n"
            "             default:      8 chains, all threads\n"
            "             extreme:      16 chains, all threads (fastest measured;\n"
            "                           may spill registers on some CPUs)\n"
            "  --score:   unknown-prompt mode: count interval hits over up to\n"
            "             512 tokens and report the top 10 seeds instead of\n"
            "             requiring an exact prefix match; report_prefix then\n"
            "             is a minimum score to print immediately (0 = off)\n"
            "  start/end: seed range [start, end), end <= 4294967296\n"
            "  threads:   0 = hardware concurrency (default)\n"
            "  report_prefix: print candidates matching at least this many\n"
            "                 leading tokens (default 16)\n"
            "  offset:    draw shift, token i checked against draw i+offset\n"
            "                 (default 0; try -1/+1 if tokenization may differ)\n"
            "  --widen=EPS: widen every interval by EPS on both sides before\n"
            "             scanning. Use when extraction-time distributions are\n"
            "             systematically shifted vs generation time (prefill vs\n"
            "             incremental numeric drift, hybrid recurrent models):\n"
            "             try 0.02, then 0.05, and replay-verify candidates.\n"
            "             Wider intervals = more false candidates, same speed.\n"
            "  %s --selftest\n", argv[0], argv[0]);
        return argc < 4 ? 2 : 0;
    }
    auto intervals = load_intervals(argv[1]);
    if (widen > 0) {
        for (auto& iv : intervals) {
            iv.lo = iv.lo > widen ? iv.lo - widen : 0.0;
            iv.hi = iv.hi + widen < 1.0 ? iv.hi + widen : 1.0;
        }
        fprintf(stderr, "widened %zu intervals by %.4f per side\n",
                intervals.size(), widen);
    }
    uint64_t start = strtoull(argv[2], nullptr, 10);
    uint64_t end = strtoull(argv[3], nullptr, 10);
    int threads = argc >= 5 ? atoi(argv[4]) : 0;
    int report_prefix = argc >= 6 ? atoi(argv[5]) : (score_mode ? 0 : 16);
    int offset = argc >= 7 ? atoi(argv[6]) : 0;
    if (intervals.empty()) { fprintf(stderr, "no intervals found in %s\n", argv[1]); return 2; }
    if (start >= end || end > 4294967296ull) {
        fprintf(stderr, "invalid range [%llu,%llu): need start < end <= 4294967296\n",
                (unsigned long long)start, (unsigned long long)end);
        return 2;
    }
    if (threads <= 0) {
        threads = (int)std::thread::hardware_concurrency();
        if (threads <= 0) threads = 4;
        if (strcmp(profile, "conservative") == 0)
            threads = std::min(4, std::max(1, threads / 2));
    }
    Backend backend = detect_backend();
    if (const char* env = getenv("SEED_SEARCH_BACKEND")) {
        if (strcmp(env, "scalar") == 0) backend = Backend::Scalar;
        else if (strcmp(env, "avx2") == 0) backend = Backend::AVX2;
        else if (strcmp(env, "avx512") == 0) backend = Backend::AVX512;
        else if (strcmp(env, "neon") == 0) backend = Backend::NEON;
        else { fprintf(stderr, "unknown SEED_SEARCH_BACKEND=%s\n", env); return 2; }
        if (!backend_available(backend)) {
            fprintf(stderr, "backend %s not available on this CPU/build\n", env);
            return 2;
        }
    }
    if (offset < -6 || offset > 6) backend = Backend::Scalar;  // SIMD screen window
    int chains = profile_chains;
    if (const char* env = getenv("SEED_SEARCH_CHAINS")) {
        chains = atoi(env);
        if (chains != 1 && chains != 2 && chains != 4 && chains != 8 &&
            chains != 16 && chains != 32) {
            fprintf(stderr, "SEED_SEARCH_CHAINS must be 1, 2, 4, 8, 16 or 32\n");
            return 2;
        }
    }
    using ScreenFn = void (*)(uint32_t, const Interval*, int, int, uint32_t*);
    ScreenFn screen_fn = nullptr;
    int lanes_per_chain = 1;
#if defined(SEED_X86)
    if (backend == Backend::AVX512) {
        lanes_per_chain = 16;
        screen_fn = chains == 1 ? screen_avx512_impl<1> : chains == 2 ? screen_avx512_impl<2>
                    : chains == 4 ? screen_avx512_impl<4> : chains == 8 ? screen_avx512_impl<8>
                    : chains == 16 ? screen_avx512_impl<16> : screen_avx512_impl<32>;
    } else if (backend == Backend::AVX2) {
        lanes_per_chain = 8;
        screen_fn = chains == 1 ? screen_avx2_impl<1> : chains == 2 ? screen_avx2_impl<2>
                    : chains == 4 ? screen_avx2_impl<4> : chains == 8 ? screen_avx2_impl<8>
                    : chains == 16 ? screen_avx2_impl<16> : screen_avx2_impl<32>;
    }
#elif defined(SEED_ARM64)
    if (backend == Backend::NEON) {
        lanes_per_chain = 4;
        screen_fn = chains == 1 ? screen_neon_impl<1> : chains == 2 ? screen_neon_impl<2>
                    : chains == 4 ? screen_neon_impl<4> : chains == 8 ? screen_neon_impl<8>
                    : chains == 16 ? screen_neon_impl<16> : screen_neon_impl<32>;
    }
#endif
    int batch = screen_fn ? chains * lanes_per_chain : 1;
    printf("intervals=%zu range=[%llu,%llu) threads=%d offset=%d backend=%s batch=%d profile=%s mode=%s\n",
           intervals.size(), (unsigned long long)start, (unsigned long long)end,
           threads, offset, backend_name(backend), batch, profile,
           score_mode ? "score" : "exact");
    fflush(stdout);

    const uint64_t CHUNK = 1ull << 24;  // 16.7M seeds per chunk
    uint64_t n_chunks = (end - start + CHUNK - 1) / CHUNK;
    std::atomic<uint64_t> next_chunk{0};
    std::atomic<uint64_t> done_chunks{0};
    std::atomic<int> best_prefix{0};
    std::mutex print_mu;
    std::vector<std::pair<int, uint64_t>> global_top;  // score mode, guarded by print_mu
    auto t0 = std::chrono::steady_clock::now();

    auto worker = [&]() {
        while (true) {
            uint64_t c = next_chunk.fetch_add(1);
            if (c >= n_chunks) break;
            uint64_t lo = start + c * CHUNK;
            uint64_t hi = std::min(lo + CHUNK, end);
            auto check_one = [&](uint64_t s) {
                int p = match_prefix((uint32_t)s, intervals.data(), (int)intervals.size(), offset);
                if (p >= report_prefix) {
                    std::lock_guard<std::mutex> lock(print_mu);
                    if (p == (int)intervals.size())
                        printf("FULL-MATCH seed=%llu prefix=%d\n", (unsigned long long)s, p);
                    else
                        printf("candidate seed=%llu prefix=%d/%zu\n",
                               (unsigned long long)s, p, intervals.size());
                    fflush(stdout);
                }
                int cur = best_prefix.load();
                while (p > cur && !best_prefix.compare_exchange_weak(cur, p)) {}
            };
            uint64_t s = lo;
            if (score_mode) {
                std::vector<std::pair<int, uint64_t>> local_top;
                auto consider = [&](uint64_t seed, int score) {
                    if (report_prefix > 0 && score >= report_prefix) {
                        std::lock_guard<std::mutex> lock(print_mu);
                        printf("candidate seed=%llu score=%d\n",
                               (unsigned long long)seed, score);
                        fflush(stdout);
                    }
                    if (local_top.size() < 10 || score > local_top.back().first) {
                        local_top.emplace_back(score, seed);
                        std::sort(local_top.begin(), local_top.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                        if (local_top.size() > 10) local_top.resize(10);
                    }
                    int cur = best_prefix.load();
                    while (score > cur && !best_prefix.compare_exchange_weak(cur, score)) {}
                };
                int scores[16];
#if defined(SEED_X86)
                if (backend == Backend::AVX512) {
                    for (; s + 16 <= hi; s += 16) {
                        score16_avx512((uint32_t)s, intervals.data(),
                                       (int)intervals.size(), offset, scores);
                        for (int lane = 0; lane < 16; lane++) consider(s + lane, scores[lane]);
                    }
                } else if (backend == Backend::AVX2) {
                    for (; s + 8 <= hi; s += 8) {
                        score8_avx2((uint32_t)s, intervals.data(),
                                    (int)intervals.size(), offset, scores);
                        for (int lane = 0; lane < 8; lane++) consider(s + lane, scores[lane]);
                    }
                }
#elif defined(SEED_ARM64)
                if (backend == Backend::NEON) {
                    for (; s + 4 <= hi; s += 4) {
                        score4_neon((uint32_t)s, intervals.data(),
                                    (int)intervals.size(), offset, scores);
                        for (int lane = 0; lane < 4; lane++) consider(s + lane, scores[lane]);
                    }
                }
#endif
                for (; s < hi; s++)
                    consider(s, score_seed((uint32_t)s, intervals.data(),
                                           (int)intervals.size(), offset));
                std::lock_guard<std::mutex> lock(print_mu);
                global_top.insert(global_top.end(), local_top.begin(), local_top.end());
                std::sort(global_top.begin(), global_top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
                global_top.erase(std::unique(global_top.begin(), global_top.end(),
                                             [](const auto& a, const auto& b) {
                                                 return a.second == b.second;
                                             }),
                                 global_top.end());
                if (global_top.size() > 10) global_top.resize(10);
            } else if (screen_fn) {
                uint32_t masks[32];
                for (; s + (uint64_t)batch <= hi; s += batch) {
                    screen_fn((uint32_t)s, intervals.data(),
                              (int)intervals.size(), offset, masks);
                    for (int b = 0; b < chains; b++) {
                        uint32_t mask = masks[b];
                        for (int lane = 0; lane < lanes_per_chain; lane++)
                            if (mask & (1u << lane))
                                check_one(s + b * lanes_per_chain + lane);
                    }
                }
                for (; s < hi; s++) check_one(s);
            } else {
                for (; s < hi; s++) check_one(s);
            }
            uint64_t done = done_chunks.fetch_add(1) + 1;
            if (done % 8 == 0 || done == n_chunks) {
                double sec = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t0).count();
                double frac = (double)done / n_chunks;
                std::lock_guard<std::mutex> lock(print_mu);
                printf("progress %llu/%llu chunks (%.1f%%) elapsed %.0fs eta %.0fs best_%s=%d\n",
                       (unsigned long long)done, (unsigned long long)n_chunks,
                       frac * 100, sec, frac > 0 ? sec / frac - sec : 0,
                       score_mode ? "score" : "prefix", best_prefix.load());
                fflush(stdout);
            }
        }
    };

    std::vector<std::thread> pool;
    for (int i = 0; i < threads; i++) pool.emplace_back(worker);
    for (auto& t : pool) t.join();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (score_mode) {
        int i0 = std::max(0, -offset);
        int m = std::min((int)intervals.size() - i0, 512);
        double mean = 0, var = 0;
        for (int t = 0; t < m; t++) {
            double w = intervals[i0 + t].hi - intervals[i0 + t].lo;
            mean += w;
            var += w * (1 - w);
        }
        printf("done %.1fs rate %.2fM seeds/s\n", sec, (end - start) / sec / 1e6);
        printf("chance level: mean %.1f hits, sd %.1f over %d tokens\n",
               mean, std::sqrt(var), m);
        printf("top seeds:\n");
        for (auto& [score, seed] : global_top)
            printf("  seed=%llu score=%d/%d (%.1f sd above chance)\n",
                   (unsigned long long)seed, score, m,
                   var > 0 ? (score - mean) / std::sqrt(var) : 0.0);
    } else {
        printf("done %.1fs rate %.2fM seeds/s best_prefix=%d/%zu\n", sec,
               (end - start) / sec / 1e6, best_prefix.load(), intervals.size());
    }
    return 0;
}
