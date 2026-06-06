#include "simd.h"
#include <cstddef>

namespace vdb {

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
// x86: use AVX2 intrinsics
#include <immintrin.h>

float l2_avx2(const float* a, const float* b, size_t dim) {
    __m256 sum = _mm256_setzero_ps();
    size_t i = 0;

    for (; i + 8 <= dim; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 diff = _mm256_sub_ps(va, vb);
        sum = _mm256_fmadd_ps(diff, diff, sum);
    }

    float tmp[8];
    _mm256_storeu_ps(tmp, sum);

    float res = tmp[0] + tmp[1] + tmp[2] + tmp[3]
              + tmp[4] + tmp[5] + tmp[6] + tmp[7];

    for (; i < dim; ++i) {
        float d = a[i] - b[i];
        res += d * d;
    }

    return res;
}

#elif defined(__aarch64__) || defined(__ARM_NEON)
// ARM: use NEON intrinsics
#include <arm_neon.h>

float l2_avx2(const float* a, const float* b, size_t dim) {
    float32x4_t sum = vdupq_n_f32(0.0f);
    size_t i = 0;

    for (; i + 4 <= dim; i += 4) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        float32x4_t diff = vsubq_f32(va, vb);
        sum = vfmaq_f32(sum, diff, diff);
    }

    // Horizontal sum of 4 floats
    float res = vaddvq_f32(sum);

    // Handle remainder
    for (; i < dim; ++i) {
        float d = a[i] - b[i];
        res += d * d;
    }

    return res;
}

#else
// Scalar fallback
float l2_avx2(const float* a, const float* b, size_t dim) {
    float res = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        float d = a[i] - b[i];
        res += d * d;
    }
    return res;
}

#endif

}
