#include <arm_neon.h>
#include <stdint.h>

void sq8uL2Neon(const float *__restrict__ query, const uint8_t *__restrict__ code,
                    const float *__restrict__ mins, const float *__restrict__ invScales,
                    int64_t dim, float *__restrict__ out) {


    // Avoid literal-pool constants; keep generator relocation-free.
    uint32x4_t z = vdupq_n_u32(0);
    float32x4_t sum = vreinterpretq_f32_u32(z);

    int64_t j = 0;
    for (; j <= dim - 8; j += 8) {
        // Load 8 uint8 codes
        uint8x8_t v_u8 = vld1_u8(code + j);

        // Expand to uint16
        uint16x8_t v_u16 = vmovl_u8(v_u8);

        // Split into two uint32x4 -> float32x4
        uint32x4_t v_u32_low = vmovl_u16(vget_low_u16(v_u16));
        uint32x4_t v_u32_high = vmovl_u16(vget_high_u16(v_u16));

        float32x4_t v_f32_low = vcvtq_f32_u32(v_u32_low);
        float32x4_t v_f32_high = vcvtq_f32_u32(v_u32_high);

        // Load mins and invScales
        float32x4_t v_min_low = vld1q_f32(mins + j);
        float32x4_t v_min_high = vld1q_f32(mins + j + 4);

        float32x4_t v_invScale_low = vld1q_f32(invScales + j);
        float32x4_t v_invScale_high = vld1q_f32(invScales + j + 4);

        // Reconstruct: min + val * invScale
        float32x4_t v_rec_low = vfmaq_f32(v_min_low, v_f32_low, v_invScale_low);
        float32x4_t v_rec_high = vfmaq_f32(v_min_high, v_f32_high, v_invScale_high);

        // Load query
        float32x4_t v_q_low = vld1q_f32(query + j);
        float32x4_t v_q_high = vld1q_f32(query + j + 4);

        // Diff
        float32x4_t v_diff_low = vsubq_f32(v_q_low, v_rec_low);
        float32x4_t v_diff_high = vsubq_f32(v_q_high, v_rec_high);

        // Accumulate squared diff
        sum = vfmaq_f32(sum, v_diff_low, v_diff_low);
        sum = vfmaq_f32(sum, v_diff_high, v_diff_high);
    }

    // Handle remaining elements
    float s = vaddvq_f32(sum);
    for (; j < dim; j++) {
        float val = mins[j] + (float)code[j] * invScales[j];
        float diff = query[j] - val;
        s += diff * diff;
    }
    *out = s;
}
