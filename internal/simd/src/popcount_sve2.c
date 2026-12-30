#ifdef __ARM_FEATURE_SVE2
#include <arm_sve.h>
#include <stdint.h>

// popcount_sve2.c - SVE2 optimized popcount and hamming distance operations
//
// SVE2 provides efficient bit manipulation operations including
// population count (number of set bits) and bitwise operations.

// popcountSve2 counts the total number of set bits in a byte array.
long long hammingSve2(const unsigned char *a, const unsigned char *b, int64_t n) {
    long long result = 0;
    int64_t i = 0;
    
    svbool_t pg8 = svptrue_b8();
    int64_t vl8 = svcntb();
    
    // Process full SVE vectors
    for (; i + vl8 <= n; i += vl8) {
        // Load bytes from both arrays
        svuint8_t va = svld1_u8(pg8, a + i);
        svuint8_t vb = svld1_u8(pg8, b + i);
        
        // XOR to find differing bits
        svuint8_t xored = sveor_u8_x(pg8, va, vb);
        
        // Count bits per byte
        svuint8_t cnt = svcnt_u8_x(pg8, xored);
        
        // Use horizontal add to sum the popcount results
        result += svaddv_u8(pg8, cnt);
    }
    
    // Handle tail with predicated load
    if (i < n) {
        svbool_t pg_tail = svwhilelt_b8(i, n);
        svuint8_t va = svld1_u8(pg_tail, a + i);
        svuint8_t vb = svld1_u8(pg_tail, b + i);
        svuint8_t xored = sveor_u8_x(pg_tail, va, vb);
        svuint8_t cnt = svcnt_u8_x(pg_tail, xored);
        result += svaddv_u8(pg_tail, cnt);
    }
    
    return result;
}
#endif
