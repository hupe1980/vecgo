package quantization

import (
	"github.com/stretchr/testify/require"
	"testing"
)

func TestScalarBoundsRoundtrip(t *testing.T) {
	for _, width := range []float32{0, 1e-37, 1e-10, 1} {
		q := NewScalarQuantizer(2)
		maxs := []float32{width, 3}
		require.NoError(t, q.Train([][]float32{{0, 3}, maxs}))
		b, err := q.MarshalBinary()
		require.NoError(t, err)
		bounds, loaded := NewScalarQuantizer(2), NewScalarQuantizer(2)
		require.NoError(t, bounds.SetBounds(q.Mins(), q.Maxs()))
		require.NoError(t, loaded.UnmarshalBinary(b))
		for _, sq := range []*ScalarQuantizer{q, bounds, loaded} {
			code, err := sq.Encode(maxs)
			require.NoError(t, err)
			if width > 0 {
				require.Equal(t, byte(255), code[0])
			}
			require.Zero(t, code[1])
			got, err := sq.Decode(code)
			require.NoError(t, err)
			require.InDelta(t, width, got[0], float64(width)*1e-5)
			require.Equal(t, float32(3), got[1])
		}
	}
}
