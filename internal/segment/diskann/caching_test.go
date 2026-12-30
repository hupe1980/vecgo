package diskann

import (
	"context"
	"encoding/binary"
	"math"
	"testing"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/internal/cache"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCachingIntegration(t *testing.T) {
	// Create a valid segment file
	h := FileHeader{
		Magic:        MagicNumber,
		Version:      Version,
		RowCount:     2,
		Dim:          4,
		MaxDegree:    2,
		PKOffset:     HeaderSize,
		VectorOffset: HeaderSize + 16,               // 2 rows * 8 bytes
		GraphOffset:  HeaderSize + 16 + (2 * 4 * 4), // Vectors end
	}

	// Create data
	buf := h.Encode()
	// Pad to PKOffset
	buf = append(buf, make([]byte, h.PKOffset-uint64(len(buf)))...)

	// PKs: 1, 2
	pkBuf := make([]byte, 16)
	binary.LittleEndian.PutUint64(pkBuf[0:], 1)
	binary.LittleEndian.PutUint64(pkBuf[8:], 2)
	buf = append(buf, pkBuf...)

	// Vectors: [1.0 ...], [2.0 ...]
	vecBuf := make([]byte, 2*4*4)
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(vecBuf[i*4:], math.Float32bits(1.0))
	}
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(vecBuf[16+i*4:], math.Float32bits(2.0))
	}
	buf = append(buf, vecBuf...)

	// Graph: [0, 0], [0, 0]
	graphBuf := make([]byte, 2*2*4)
	buf = append(buf, graphBuf...)

	ctx := t.Context()
	store := blobstore.NewMemoryStore()
	require.NoError(t, store.Put(ctx, "graph", buf))
	c := cache.NewShardedLRUBlockCache(1<<20, 4096, nil)
	cached := blobstore.NewCachingStore(store, c, 4096)
	blob, err := cached.Open(ctx, "graph")
	require.NoError(t, err)
	s, err := Open(ctx, blob)
	require.NoError(t, err)
	defer s.Close()
	vec, err := s.Get(context.Background(), 0)
	require.NoError(t, err)
	assert.Equal(t, float32(1), vec[0])
	_, err = s.readGraphNode(ctx, 0, make([]uint32, s.header.MaxDegree))
	require.NoError(t, err)
	hits, misses := c.Stats()
	assert.EqualValues(t, 1, misses)
	assert.GreaterOrEqual(t, hits, int64(2))
}
