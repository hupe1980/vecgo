//go:build arm64 && !noasm

package simd

import "unsafe"

// init sets the SIMD kernel pointers based on the active ISA.
// This runs after capability_arm64.go init() has detected CPU features
// and selected the active ISA.
func init() {
	switch activeISA {
	case NEON:
		setNEONKernels()
	case SVE2:
		setSVE2Kernels()
	}
}

// ============================================================================
// NEON Kernels
// ============================================================================

func setNEONKernels() {
	kernelDot = dotNEON
	kernelSquaredL2 = squaredL2NEON
	kernelSquaredL2Bounded = squaredL2BoundedNEON
	kernelScale = scaleNEON
	kernelPqAdc = pqAdcNEON
	kernelDotBatch = dotBatchNEON
	kernelSquaredL2Batch = squaredL2BatchNEON
	kernelHamming = hammingNEON
	kernelSQ8uL2BatchPerDim = sq8uL2BatchPerDimensionNEON
	kernelInt4L2Distance = int4L2DistanceNEON
	kernelInt4L2DistancePrecomputed = int4L2DistancePrecomputedNEON
}

func dotNEON(a, b []float32) float32 {
	var ret float32
	if len(a) > 0 {
		dotProductNeon(unsafe.Pointer(&a[0]), unsafe.Pointer(&b[0]), int64(len(a)), unsafe.Pointer(&ret))
	}
	return ret
}

func squaredL2NEON(a, b []float32) float32 {
	var ret float32
	if len(a) > 0 {
		squaredL2Neon(unsafe.Pointer(&a[0]), unsafe.Pointer(&b[0]), int64(len(a)), unsafe.Pointer(&ret))
	}
	return ret
}

func squaredL2BoundedNEON(a, b []float32, bound float32) (float32, bool) {
	if len(a) == 0 {
		return 0, false
	}
	var result float32
	var exceeded int32
	squaredL2BoundedNeon(
		unsafe.Pointer(&a[0]),
		unsafe.Pointer(&b[0]),
		int64(len(a)),
		bound,
		unsafe.Pointer(&result),
		unsafe.Pointer(&exceeded),
	)
	return result, exceeded != 0
}

func scaleNEON(a []float32, scalar float32) {
	if len(a) > 0 {
		scaleNeon(unsafe.Pointer(&a[0]), int64(len(a)), unsafe.Pointer(&scalar))
	}
}

func pqAdcNEON(table []float32, codes []byte, m int) float32 {
	var ret float32
	if m > 0 {
		pqAdcLookupNeon(unsafe.Pointer(&table[0]), unsafe.Pointer(&codes[0]), int64(m), unsafe.Pointer(&ret))
	}
	return ret
}

func squaredL2BatchNEON(query []float32, targets []float32, dim int, out []float32) {
	if len(out) > 0 {
		squaredL2BatchNeon(unsafe.Pointer(&query[0]), unsafe.Pointer(&targets[0]), int64(dim), int64(len(out)), unsafe.Pointer(&out[0]))
	}
}

func dotBatchNEON(query []float32, targets []float32, dim int, out []float32) {
	if len(out) > 0 {
		dotBatchNeon(unsafe.Pointer(&query[0]), unsafe.Pointer(&targets[0]), int64(dim), int64(len(out)), unsafe.Pointer(&out[0]))
	}
}

func hammingNEON(a, b []byte) int {
	if len(a) == 0 {
		return 0
	}
	return int(hammingNeon(unsafe.Pointer(&a[0]), unsafe.Pointer(&b[0]), int64(len(a))))
}

func sq8uL2BatchPerDimensionNEON(query []float32, codes []byte, mins, invScales []float32, dim int, out []float32) {
	if dim <= 0 {
		return
	}
	for i := range out {
		sq8uL2Neon(unsafe.Pointer(&query[0]), unsafe.Pointer(&codes[i*dim]), unsafe.Pointer(&mins[0]), unsafe.Pointer(&invScales[0]), int64(dim), unsafe.Pointer(&out[i]))
	}
}

func int4L2DistanceNEON(query []float32, code []byte, minVal, diff []float32) float32 {
	var ret float32
	if len(query) > 0 {
		int4L2DistanceNeon(
			unsafe.Pointer(&query[0]),
			unsafe.Pointer(&code[0]),
			int64(len(query)),
			unsafe.Pointer(&minVal[0]),
			unsafe.Pointer(&diff[0]),
			unsafe.Pointer(&ret),
		)
	}
	return ret
}

func int4L2DistancePrecomputedNEON(query []float32, code []byte, lookupTable []float32) float32 {
	var ret float32
	if len(query) > 0 {
		int4L2DistancePrecomputedNeon(
			unsafe.Pointer(&query[0]),
			unsafe.Pointer(&code[0]),
			int64(len(query)),
			unsafe.Pointer(&lookupTable[0]),
			unsafe.Pointer(&ret),
		)
	}
	return ret
}

// ============================================================================
// SVE2 Kernels
// ============================================================================

func setSVE2Kernels() {
	kernelDot = dotSVE2
	kernelSquaredL2 = squaredL2SVE2
	kernelSquaredL2Bounded = squaredL2BoundedSVE2
	kernelScale = scaleSVE2
	kernelPqAdc = pqAdcSVE2
	kernelDotBatch = dotBatchSVE2
	kernelSquaredL2Batch = squaredL2BatchSVE2
	kernelHamming = hammingSVE2
	kernelSQ8uL2BatchPerDim = sq8uL2BatchPerDimensionSVE2
}

func dotSVE2(a, b []float32) float32 {
	var ret float32
	if len(a) > 0 {
		dotProductSve2(unsafe.Pointer(&a[0]), unsafe.Pointer(&b[0]), int64(len(a)), unsafe.Pointer(&ret))
	}
	return ret
}

func squaredL2SVE2(a, b []float32) float32 {
	var ret float32
	if len(a) > 0 {
		squaredL2Sve2(unsafe.Pointer(&a[0]), unsafe.Pointer(&b[0]), int64(len(a)), unsafe.Pointer(&ret))
	}
	return ret
}

func squaredL2BoundedSVE2(a, b []float32, bound float32) (float32, bool) {
	if len(a) == 0 {
		return 0, false
	}
	var result float32
	var exceeded int32
	squaredL2BoundedSve2(
		unsafe.Pointer(&a[0]),
		unsafe.Pointer(&b[0]),
		int64(len(a)),
		bound,
		unsafe.Pointer(&result),
		unsafe.Pointer(&exceeded),
	)
	return result, exceeded != 0
}

func scaleSVE2(a []float32, scalar float32) {
	if len(a) > 0 {
		scaleSve2(unsafe.Pointer(&a[0]), int64(len(a)), unsafe.Pointer(&scalar))
	}
}

func pqAdcSVE2(table []float32, codes []byte, m int) float32 {
	var ret float32
	if m > 0 {
		pqAdcLookupSve2(unsafe.Pointer(&table[0]), unsafe.Pointer(&codes[0]), int64(m), unsafe.Pointer(&ret))
	}
	return ret
}

func squaredL2BatchSVE2(query []float32, targets []float32, dim int, out []float32) {
	if len(out) > 0 {
		squaredL2BatchSve2(unsafe.Pointer(&query[0]), unsafe.Pointer(&targets[0]), int64(dim), int64(len(out)), unsafe.Pointer(&out[0]))
	}
}

func dotBatchSVE2(query []float32, targets []float32, dim int, out []float32) {
	if len(out) > 0 {
		dotBatchSve2(unsafe.Pointer(&query[0]), unsafe.Pointer(&targets[0]), int64(dim), int64(len(out)), unsafe.Pointer(&out[0]))
	}
}

func hammingSVE2(a, b []byte) int {
	if len(a) == 0 {
		return 0
	}
	return int(hammingSve2(unsafe.Pointer(&a[0]), unsafe.Pointer(&b[0]), int64(len(a))))
}

func sq8uL2BatchPerDimensionSVE2(query []float32, codes []byte, mins, invScales []float32, dim int, out []float32) {
	if dim <= 0 {
		return
	}
	for i := range out {
		sq8uL2Sve2(unsafe.Pointer(&query[0]), unsafe.Pointer(&codes[i*dim]), unsafe.Pointer(&mins[0]), unsafe.Pointer(&invScales[0]), int64(dim), unsafe.Pointer(&out[i]))
	}
}
