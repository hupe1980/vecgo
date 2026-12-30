package engine

import (
	"context"
	"strconv"
	"strings"
	"testing"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestIntrospection(t *testing.T) {
	dir := t.TempDir()
	e, err := OpenLocal(context.Background(), dir, WithDimension(2), WithMetric(distance.MetricL2))
	require.NoError(t, err)
	defer e.Close()

	// Initial stats
	stats := e.Stats()
	assert.Equal(t, 0, stats.SegmentCount)

	// Insert
	_, err = e.Insert(context.Background(), []float32{1.0, 0.0}, nil, nil)
	require.NoError(t, err)

	stats = e.Stats()
	assert.Greater(t, stats.MemoryUsageBytes, int64(0))

	// Flush
	err = e.Commit(context.Background())
	require.NoError(t, err)

	stats = e.Stats()
	assert.Equal(t, 1, stats.SegmentCount)
	assert.Greater(t, stats.DiskUsageBytes, int64(0))

	infos := e.SegmentInfo()
	assert.Len(t, infos, 1)
	assert.Equal(t, uint32(1), infos[0].RowCount)
}

func TestWideMetadataPublication(t *testing.T) {
	ctx, dir := t.Context(), t.TempDir()
	db, err := OpenLocal(ctx, dir, WithDimension(2), WithMetric(distance.MetricL2))
	require.NoError(t, err)
	d := make(metadata.Document, 65537)
	for i := range 65536 {
		d[strconv.Itoa(i)] = metadata.Null()
	}
	long := strings.Repeat("x", 65536)
	d[long] = metadata.String(long)
	id, err := db.Insert(ctx, []float32{1, 2}, d, nil)
	require.NoError(t, err)
	require.NoError(t, db.Commit(ctx))
	require.NoError(t, db.Close())
	rd, err := OpenLocal(ctx, dir, ReadOnly())
	require.NoError(t, err)
	defer rd.Close()
	rec, err := rd.Get(ctx, id)
	require.NoError(t, err)
	require.Len(t, rec.Metadata, len(d))
	require.Equal(t, long, rec.Metadata[long].StringValue())
}
