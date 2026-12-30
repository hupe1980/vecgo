#include <immintrin.h>
#include <stdint.h>

void sq8uL2Avx512(const float *__restrict__ query, const uint8_t *__restrict__ code,
                                   const float *__restrict__ mins, const float *__restrict__ invScales,
                                   int64_t dim, float *__restrict__ out) {

    __m512 sum = _mm512_setzero_ps();

    int64_t j = 0;
    for (; j <= dim - 16; j += 16) {
        // Load 16 uint8 codes
        __m128i v_u8 = _mm_loadu_si128((__m128i const*)(code + j));
        // Zero extend to int32 (AVX-512 supports cvtepu8_epi32)
        __m512i v_i32 = _mm512_cvtepu8_epi32(v_u8);
        // Convert to float
        __m512 v_f32 = _mm512_cvtepi32_ps(v_i32);

        // Load per-dimension min and invScale
        __m512 v_min = _mm512_loadu_ps(mins + j);
        __m512 v_invScale = _mm512_loadu_ps(invScales + j);

        // Reconstruct: val = min + code * invScale
        // FMA: a * b + c -> v_f32 * v_invScale + v_min
        __m512 v_rec = _mm512_fmadd_ps(v_f32, v_invScale, v_min);

        // Load query
        __m512 v_q = _mm512_loadu_ps(query + j);

        // Diff
        __m512 v_diff = _mm512_sub_ps(v_q, v_rec);

        // Accumulate squared diff
        sum = _mm512_fmadd_ps(v_diff, v_diff, sum);
    }

    float total = _mm512_reduce_add_ps(sum);

    // Remainder
    for (; j < dim; j++) {
        float rec = mins[j] + (float)code[j] * invScales[j];
        float diff = query[j] - rec;
        total += diff * diff;
    }

    *out = total;
}
