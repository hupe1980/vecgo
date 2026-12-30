#include <immintrin.h>
#include <stdint.h>

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

void sq8uL2Avx2(const float *__restrict__ query, const uint8_t *__restrict__ code,
                                const float *__restrict__ mins, const float *__restrict__ invScales,
                                int64_t dim, float *__restrict__ out) {


    // Four accumulators for better ILP
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();
    __m256 sum4 = _mm256_setzero_ps();

    int64_t j = 0;
    for (; j <= dim - 32; j += 32) {
        // Load 32 uint8 codes in 4 batches of 8
        __m128i v_u8_1 = _mm_loadl_epi64((__m128i const*)(code + j));
        __m128i v_u8_2 = _mm_loadl_epi64((__m128i const*)(code + j + 8));
        __m128i v_u8_3 = _mm_loadl_epi64((__m128i const*)(code + j + 16));
        __m128i v_u8_4 = _mm_loadl_epi64((__m128i const*)(code + j + 24));

        // Zero extend to int32
        __m256i v_i32_1 = _mm256_cvtepu8_epi32(v_u8_1);
        __m256i v_i32_2 = _mm256_cvtepu8_epi32(v_u8_2);
        __m256i v_i32_3 = _mm256_cvtepu8_epi32(v_u8_3);
        __m256i v_i32_4 = _mm256_cvtepu8_epi32(v_u8_4);

        // Convert to float
        __m256 v_f32_1 = _mm256_cvtepi32_ps(v_i32_1);
        __m256 v_f32_2 = _mm256_cvtepi32_ps(v_i32_2);
        __m256 v_f32_3 = _mm256_cvtepi32_ps(v_i32_3);
        __m256 v_f32_4 = _mm256_cvtepi32_ps(v_i32_4);

        // Load per-dimension min and invScale
        __m256 v_min_1 = _mm256_loadu_ps(mins + j);
        __m256 v_min_2 = _mm256_loadu_ps(mins + j + 8);
        __m256 v_min_3 = _mm256_loadu_ps(mins + j + 16);
        __m256 v_min_4 = _mm256_loadu_ps(mins + j + 24);

        __m256 v_invScale_1 = _mm256_loadu_ps(invScales + j);
        __m256 v_invScale_2 = _mm256_loadu_ps(invScales + j + 8);
        __m256 v_invScale_3 = _mm256_loadu_ps(invScales + j + 16);
        __m256 v_invScale_4 = _mm256_loadu_ps(invScales + j + 24);

        // Reconstruct: val = min + code * invScale
        __m256 v_rec_1 = _mm256_fmadd_ps(v_f32_1, v_invScale_1, v_min_1);
        __m256 v_rec_2 = _mm256_fmadd_ps(v_f32_2, v_invScale_2, v_min_2);
        __m256 v_rec_3 = _mm256_fmadd_ps(v_f32_3, v_invScale_3, v_min_3);
        __m256 v_rec_4 = _mm256_fmadd_ps(v_f32_4, v_invScale_4, v_min_4);

        // Load query
        __m256 v_q_1 = _mm256_loadu_ps(query + j);
        __m256 v_q_2 = _mm256_loadu_ps(query + j + 8);
        __m256 v_q_3 = _mm256_loadu_ps(query + j + 16);
        __m256 v_q_4 = _mm256_loadu_ps(query + j + 24);

        // Diff
        __m256 v_diff_1 = _mm256_sub_ps(v_q_1, v_rec_1);
        __m256 v_diff_2 = _mm256_sub_ps(v_q_2, v_rec_2);
        __m256 v_diff_3 = _mm256_sub_ps(v_q_3, v_rec_3);
        __m256 v_diff_4 = _mm256_sub_ps(v_q_4, v_rec_4);

        // Accumulate squared diff
        sum1 = _mm256_fmadd_ps(v_diff_1, v_diff_1, sum1);
        sum2 = _mm256_fmadd_ps(v_diff_2, v_diff_2, sum2);
        sum3 = _mm256_fmadd_ps(v_diff_3, v_diff_3, sum3);
        sum4 = _mm256_fmadd_ps(v_diff_4, v_diff_4, sum4);
    }

    // Process remaining 8-element chunks
    for (; j <= dim - 8; j += 8) {
        __m128i v_u8 = _mm_loadl_epi64((__m128i const*)(code + j));
        __m256i v_i32 = _mm256_cvtepu8_epi32(v_u8);
        __m256 v_f32 = _mm256_cvtepi32_ps(v_i32);

        __m256 v_min = _mm256_loadu_ps(mins + j);
        __m256 v_invScale = _mm256_loadu_ps(invScales + j);
        __m256 v_rec = _mm256_fmadd_ps(v_f32, v_invScale, v_min);

        __m256 v_q = _mm256_loadu_ps(query + j);
        __m256 v_diff = _mm256_sub_ps(v_q, v_rec);
        sum1 = _mm256_fmadd_ps(v_diff, v_diff, sum1);
    }

    // Combine accumulators
    sum1 = _mm256_add_ps(sum1, sum2);
    sum3 = _mm256_add_ps(sum3, sum4);
    sum1 = _mm256_add_ps(sum1, sum3);

    // Horizontal sum
    float total = hsum256_ps(sum1);

    // Remainder
    for (; j < dim; j++) {
        float rec = mins[j] + (float)code[j] * invScales[j];
        float diff = query[j] - rec;
        total += diff * diff;
    }

    *out = total;
}
