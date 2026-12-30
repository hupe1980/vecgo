//go:build amd64 && !noasm

package simd

import "unsafe"

// Precomputed lookup table for AVX2 popcount (nibble -> popcount)
var popcountLookup = [32]byte{
	0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
	0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
}

// Low nibble mask for AVX2 popcount
var lowNibbleMask = [32]byte{
	0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f,
	0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f,
	0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f,
	0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f,
}

// init sets the SIMD kernel pointers based on the active ISA.
// This runs after capability_amd64.go init() has detected CPU features
// and selected the active ISA.
func init() {
	switch activeISA {
	case AVX2:
		setAVX2Kernels()
	case AVX512:
		setAVX512Kernels()
	}
}

// ============================================================================
// AVX2 Kernels
// ============================================================================

// Precomputed offset tables for PQ ADC lookup (256 entries per subvector)
var pqAdcOffsets = func() []int32 {
	offsets := make([]int32, 16)
	for i := range offsets {
		offsets[i] = int32(i * 256) // element index offset for subvector i (gather scale=4 handles byte conversion)
	}
	return offsets
}()

func setAVX2Kernels() {
	kernelDot = dotAVX2
	kernelSquaredL2 = squaredL2AVX2
	kernelSquaredL2Bounded = squaredL2BoundedAVX2
	kernelScale = scaleAVX2
	kernelPqAdc = pqAdcAVX2

	kernelHamming = hammingAVX2
	kernelSQ8uL2BatchPerDim = sq8uL2BatchPerDimensionAVX2

	// Bitmap operations - use SIMD for bitwise ops
	// Popcount: Go's bits.OnesCount64 compiles to hardware POPCNT,
	// which is very efficient. Generic implementation used.
	kernelAndWords = andWordsAVX2
	kernelAndNotWords = andNotWordsAVX2
	kernelOrWords = orWordsAVX2
	kernelXorWords = xorWordsAVX2
	// kernelPopcountWords uses generic (bits.OnesCount64 -> POPCNT)
}

func dotAVX2(a, b []float32) float32 {
	var ret float32
	if len(a) > 0 {
		dotProductAvx2(unsafe.Pointer(&a[0]), unsafe.Pointer(&b[0]), int64(len(a)), unsafe.Pointer(&ret))
	}
	return ret
}

func squaredL2AVX2(a, b []float32) float32 {
	var ret float32
	if len(a) > 0 {
		squaredL2Avx2(unsafe.Pointer(&a[0]), unsafe.Pointer(&b[0]), int64(len(a)), unsafe.Pointer(&ret))
	}
	return ret
}

func squaredL2BoundedAVX2(a, b []float32, bound float32) (float32, bool) {
	if len(a) == 0 {
		return 0, false
	}
	var result float32
	var exceeded int32
	squaredL2BoundedAvx2(
		unsafe.Pointer(&a[0]),
		unsafe.Pointer(&b[0]),
		int64(len(a)),
		bound,
		unsafe.Pointer(&result),
		unsafe.Pointer(&exceeded),
	)
	return result, exceeded != 0
}

func scaleAVX2(a []float32, scalar float32) {
	if len(a) > 0 {
		scaleAvx2(unsafe.Pointer(&a[0]), int64(len(a)), unsafe.Pointer(&scalar))
	}
}

func pqAdcAVX2(table []float32, codes []byte, m int) float32 {
	var ret float32
	if m > 0 {
		pqAdcLookupAvx2(
			unsafe.Pointer(&table[0]),
			unsafe.Pointer(&codes[0]),
			int64(m),
			unsafe.Pointer(&ret),
			unsafe.Pointer(&pqAdcOffsets[0]),
		)
	}
	return ret
}

func hammingAVX2(a, b []byte) int {
	if len(a) == 0 {
		return 0
	}
	return int(hammingAvx2(
		unsafe.Pointer(&a[0]),
		unsafe.Pointer(&b[0]),
		int64(len(a)),
		unsafe.Pointer(&popcountLookup[0]),
		unsafe.Pointer(&lowNibbleMask[0]),
	))
}

func sq8uL2BatchPerDimensionAVX2(query []float32, codes []byte, mins, invScales []float32, dim int, out []float32) {
	if dim <= 0 {
		return
	}
	for i := range out {
		sq8uL2Avx2(unsafe.Pointer(&query[0]), unsafe.Pointer(&codes[i*dim]), unsafe.Pointer(&mins[0]), unsafe.Pointer(&invScales[0]), int64(dim), unsafe.Pointer(&out[i]))
	}
}

// ============================================================================
// AVX-512 Kernels
// ============================================================================

func setAVX512Kernels() {
	kernelDot = dotAVX512
	kernelSquaredL2 = squaredL2AVX512
	kernelSquaredL2Bounded = squaredL2BoundedAVX512
	kernelScale = scaleAVX512
	kernelPqAdc = pqAdcAVX512

	kernelHamming = hammingAVX512
	kernelSQ8uL2BatchPerDim = sq8uL2BatchPerDimensionAVX512

	// Bitmap operations
	kernelAndWords = andWordsAVX512
	kernelAndNotWords = andNotWordsAVX512
	kernelOrWords = orWordsAVX512
	kernelXorWords = xorWordsAVX512
	// kernelPopcountWords uses generic (bits.OnesCount64 -> POPCNT)
}

func dotAVX512(a, b []float32) float32 {
	var ret float32
	if len(a) > 0 {
		dotProductAvx512(unsafe.Pointer(&a[0]), unsafe.Pointer(&b[0]), int64(len(a)), unsafe.Pointer(&ret))
	}
	return ret
}

func squaredL2AVX512(a, b []float32) float32 {
	var ret float32
	if len(a) > 0 {
		squaredL2Avx512(unsafe.Pointer(&a[0]), unsafe.Pointer(&b[0]), int64(len(a)), unsafe.Pointer(&ret))
	}
	return ret
}

func squaredL2BoundedAVX512(a, b []float32, bound float32) (float32, bool) {
	if len(a) == 0 {
		return 0, false
	}
	var result float32
	var exceeded int32
	squaredL2BoundedAvx512(
		unsafe.Pointer(&a[0]),
		unsafe.Pointer(&b[0]),
		int64(len(a)),
		bound,
		unsafe.Pointer(&result),
		unsafe.Pointer(&exceeded),
	)
	return result, exceeded != 0
}

func scaleAVX512(a []float32, scalar float32) {
	if len(a) > 0 {
		scaleAvx512(unsafe.Pointer(&a[0]), int64(len(a)), unsafe.Pointer(&scalar))
	}
}

func pqAdcAVX512(table []float32, codes []byte, m int) float32 {
	var ret float32
	if m > 0 {
		pqAdcLookupAvx512(
			unsafe.Pointer(&table[0]),
			unsafe.Pointer(&codes[0]),
			int64(m),
			unsafe.Pointer(&ret),
			unsafe.Pointer(&pqAdcOffsets[0]),
		)
	}
	return ret
}

func hammingAVX512(a, b []byte) int {
	if len(a) == 0 {
		return 0
	}
	return int(hammingAvx512(unsafe.Pointer(&a[0]), unsafe.Pointer(&b[0]), int64(len(a))))
}

func sq8uL2BatchPerDimensionAVX512(query []float32, codes []byte, mins, invScales []float32, dim int, out []float32) {
	if dim <= 0 {
		return
	}
	for i := range out {
		sq8uL2Avx512(unsafe.Pointer(&query[0]), unsafe.Pointer(&codes[i*dim]), unsafe.Pointer(&mins[0]), unsafe.Pointer(&invScales[0]), int64(dim), unsafe.Pointer(&out[i]))
	}
}

// ============================================================================
// AVX2 Bitmap Operations
// ============================================================================

func andWordsAVX2(dst, src []uint64) {
	if len(dst) > 0 {
		andWordsAVX2Asm(unsafe.Pointer(&dst[0]), unsafe.Pointer(&src[0]), int64(len(dst)))
	}
}

func andNotWordsAVX2(dst, src []uint64) {
	if len(dst) > 0 {
		andNotWordsAVX2Asm(unsafe.Pointer(&dst[0]), unsafe.Pointer(&src[0]), int64(len(dst)))
	}
}

func orWordsAVX2(dst, src []uint64) {
	if len(dst) > 0 {
		orWordsAVX2Asm(unsafe.Pointer(&dst[0]), unsafe.Pointer(&src[0]), int64(len(dst)))
	}
}

func xorWordsAVX2(dst, src []uint64) {
	if len(dst) > 0 {
		xorWordsAVX2Asm(unsafe.Pointer(&dst[0]), unsafe.Pointer(&src[0]), int64(len(dst)))
	}
}

// NOTE: popcountWordsAVX2 removed - Go's bits.OnesCount64 compiles to hardware
// POPCNT instruction and is faster than explicit SIMD due to reduced overhead.

// ============================================================================
// AVX-512 Bitmap Operations
// ============================================================================

func andWordsAVX512(dst, src []uint64) {
	if len(dst) > 0 {
		andWordsAVX512Asm(unsafe.Pointer(&dst[0]), unsafe.Pointer(&src[0]), int64(len(dst)))
	}
}

func andNotWordsAVX512(dst, src []uint64) {
	if len(dst) > 0 {
		andNotWordsAVX512Asm(unsafe.Pointer(&dst[0]), unsafe.Pointer(&src[0]), int64(len(dst)))
	}
}

func orWordsAVX512(dst, src []uint64) {
	if len(dst) > 0 {
		orWordsAVX512Asm(unsafe.Pointer(&dst[0]), unsafe.Pointer(&src[0]), int64(len(dst)))
	}
}

func xorWordsAVX512(dst, src []uint64) {
	if len(dst) > 0 {
		xorWordsAVX512Asm(unsafe.Pointer(&dst[0]), unsafe.Pointer(&src[0]), int64(len(dst)))
	}
}

// NOTE: popcountWordsAVX512 removed - Go's bits.OnesCount64 compiles to hardware
// POPCNT instruction and is faster than explicit SIMD due to reduced overhead.
