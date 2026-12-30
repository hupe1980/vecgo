package quantization

import (
	"encoding/binary"
	"errors"
	"math"

	"github.com/hupe1980/vecgo/internal/simd"
)

// SignNormQuantizer approximates each direction with the signs of its
// coordinates. Codes store a padded bitset followed by the float32 norm.
type SignNormQuantizer struct{ dimension int }

func NewSignNormQuantizer(dimension int) *SignNormQuantizer {
	return &SignNormQuantizer{dimension: dimension}
}

// Encode quantizes a float32 vector to SignNorm representation.
// Returns binary code followed by float32 norm (little endian).
func (rq *SignNormQuantizer) Encode(v []float32) ([]byte, error) {
	if len(v) != rq.dimension {
		return nil, errors.New("vector dimension mismatch")
	}

	result := make([]byte, rq.BytesTotal())
	for i, val := range v {
		if val >= 0 {
			result[i/8] |= 1 << (i % 8)
		}
	}
	binary.LittleEndian.PutUint32(result[len(result)-4:], math.Float32bits(simd.Sqrt(simd.Dot(v, v))))
	return result, nil
}

// Decode reconstructs a float32 vector (approximate).
// It restores magnitude but direction is quantized to binary hypercube vertices.
func (rq *SignNormQuantizer) Decode(b []byte) ([]float32, error) {
	numWords := (rq.dimension + 63) / 64
	numBytes := numWords * 8

	if len(b) < numBytes+4 {
		return nil, errors.New("invalid encoded data length")
	}

	// Extract norm
	normBits := binary.LittleEndian.Uint32(b[numBytes:])
	norm := math.Float32frombits(normBits)

	// Reconstruct
	// Each component is +/- (norm / sqrt(Dim))
	scale := norm / float32(math.Sqrt(float64(rq.dimension)))
	decoded := make([]float32, rq.dimension)

	for i := 0; i < rq.dimension; i++ {
		if b[i/8]&(1<<(i%8)) != 0 {
			decoded[i] = scale
		} else {
			decoded[i] = -scale
		}
	}

	return decoded, nil
}

// Distance computes the approximate L2 distance squared between a query vector and a quantized vector.
func (rq *SignNormQuantizer) Distance(query []float32, code []byte) (float32, error) {
	q, err := rq.Encode(query)
	if err != nil {
		return 0, err
	}
	return rq.CodeDistance(q, code)
}

// CodeDistance compares two sign sketches without re-encoding the query.
func (rq *SignNormQuantizer) CodeDistance(a, b []byte) (float32, error) {
	n := rq.BytesTotal() - 4
	if rq.dimension <= 0 || len(a) != n+4 || len(b) != n+4 {
		return 0, errors.New("invalid code length")
	}
	x := math.Float32frombits(binary.LittleEndian.Uint32(a[n:]))
	y := math.Float32frombits(binary.LittleEndian.Uint32(b[n:]))
	h := float32(simd.Hamming(a[:n], b[:n]))
	return (x-y)*(x-y) + 4*x*y*(h/float32(rq.dimension)), nil
}

func (rq *SignNormQuantizer) Train(vectors [][]float32) error {
	return nil
}

func (rq *SignNormQuantizer) BytesPerDimension() int {
	return 0 // Sub-byte
}

func (rq *SignNormQuantizer) BytesTotal() int {
	numWords := (rq.dimension + 63) / 64
	return (numWords * 8) + 4
}
