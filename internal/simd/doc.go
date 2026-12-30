// Package simd dispatches numeric kernels according to CPU features.
// Build with the noasm tag to exercise the portable implementations.
package simd

//go:generate go run ./cmd/generator -all .

import "math"

// Sqrt returns the square root of x.
// Inlined wrapper for math.Sqrt - no SIMD benefit for scalar ops.
func Sqrt(x float32) float32 {
	return float32(math.Sqrt(float64(x)))
}
