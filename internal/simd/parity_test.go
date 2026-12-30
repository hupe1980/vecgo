package simd

import (
	"math"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestKernelTails(t *testing.T) {
	// Exactly representable operands isolate indexing and tail errors from rounding.
	for n := 0; n <= 259; n++ {
		a, b := make([]float32, n+1)[1:], make([]float32, n+2)[2:]
		x, y := make([]byte, n+1)[1:], make([]byte, n)
		for i := range a {
			a[i], b[i] = float32(i%11)-4, float32(i%7)-3
			x[i], y[i] = byte(i), byte(i*71)
		}
		require.Equal(t, dotGeneric(a, b), Dot(a, b), "dot length %d", n)
		d := squaredL2Generic(a, b)
		require.Equal(t, d, SquaredL2(a, b), "L2 length %d", n)
		got, exceeded := SquaredL2Bounded(a, b, d)
		require.False(t, exceeded, "equal bound length %d", n)
		require.Equal(t, d, got)
		if d > 0 {
			_, exceeded = SquaredL2Bounded(a, b, math.Nextafter32(d, 0))
			require.True(t, exceeded, "tight bound length %d", n)
		}
		require.Equal(t, hammingGeneric(x, y), Hamming(x, y), "hamming length %d", n)
		if n > 0 {
			rows := append(append([]float32{}, b...), a...)
			var scores [2]float32
			DotBatch(a, rows, n, scores[:])
			require.Equal(t, [2]float32{dotGeneric(a, b), dotGeneric(a, a)}, scores)
			SquaredL2Batch(a, rows, n, scores[:])
			require.Equal(t, [2]float32{d, 0}, scores)
		}
	}
}
func TestKernelShape(t *testing.T) {
	a, b := make([]float32, 128), make([]float32, 1)
	require.Panics(t, func() { Dot(a, b) })
	require.Panics(t, func() { SquaredL2(a, b) })
	require.Panics(t, func() { SquaredL2Bounded(a, b, 1) })
	require.Panics(t, func() { Hamming([]byte{1, 2}, []byte{1}) })
	table := make([]float32, 273*256)
	codes := make([]byte, 273)
	for i := range codes {
		table[i*256] = 1
	}
	require.Equal(t, float32(len(codes)), PqAdcLookup(table, codes, len(codes)))
}

func TestQuantizedTails(t *testing.T) {
	for n := 1; n <= 259; n++ {
		mins, steps, q := make([]float32, n), make([]float32, n), make([]float32, n)
		codes := make([]byte, n*3)
		for i := range n {
			q[i] = float32(i % 3)
			mins[i] = -2
			steps[i] = 1
		}
		for i := range codes {
			codes[i] = byte(i % 32)
		}
		var got, ref [3]float32
		Sq8uL2BatchPerDimension(q, codes, mins, steps, n, got[:])
		sq8uL2BatchPerDimensionGeneric(q, codes, mins, steps, n, ref[:])
		require.Equal(t, ref, got, "SQ8 dimension %d", n)
	}
}
