package engine

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

func scanDB(t *testing.T) *Engine {
	t.Helper()
	e, err := OpenRemote(t.Context(), blobstore.NewMemoryStore(), WithDimension(1), WithMetric(distance.MetricL2), WithDiskANNThreshold(1), WithCompactionThreshold(100), WithRetentionPolicy(RetentionPolicy{KeepVersions: 1}))
	require.NoError(t, err)
	t.Cleanup(func() {
		if !e.closed.Load() {
			require.NoError(t, e.Close())
		}
	})
	return e
}

type watchedSegment struct {
	segment.Segment
	after func()
	deny  error
}

func (s watchedSegment) FetchInto(ctx context.Context, rows []uint32, cols []string, arena *segment.FetchArena) (*segment.SimpleRecordBatch, error) {
	if s.deny != nil && (cols == nil || slices.Contains(cols, segment.ColPayload)) {
		return nil, s.deny
	}
	b, err := s.Segment.FetchInto(ctx, rows, cols, arena)
	if s.after != nil {
		s.after()
	}
	return b, err
}

func TestScanProjection(t *testing.T) {
	c := t.Context()
	e := scanDB(t)
	for i := range 5 {
		_, err := e.Insert(c, []float32{float32(i)}, metadata.Document{"k": metadata.Int(int64(i % 2))}, []byte{byte(i)})
		require.NoError(t, err)
	}
	filter := WithScanFilter(metadata.NewFilterSet(metadata.Filter{Key: "k", Operator: metadata.OpEqual, Value: metadata.Int(1)}))
	for _, layout := range []string{"active", "flat", "graph"} {
		switch layout {
		case "flat":
			require.NoError(t, e.Commit(c))
		case "graph":
			require.NoError(t, e.Compact([]model.SegmentID{1}, 1))
		}
		for mask := 0; mask < 8; mask++ {
			fields := []Field{IDField}
			for i, f := range []Field{VectorField, MetadataField, PayloadField} {
				if mask&(1<<i) != 0 {
					fields = append(fields, f)
				}
			}
			opts := []ScanOption{filter, WithScanFields(fields[0]), WithScanFields(fields[1:]...)}
			expected, err := e.GetMany(c, []model.ID{2, 4}, fields...)
			require.NoError(t, err)
			var got []*model.Record
			for rec, err := range e.Scan(c, opts...) {
				require.NoError(t, err)
				got = append(got, rec)
			}
			require.Equal(t, expected, got, layout)
			require.Len(t, got, 2)
			require.Equal(t, mask&1 == 0, got[0].Vector == nil)
			require.Equal(t, mask&2 == 0, got[0].Metadata == nil)
			require.Equal(t, mask&4 == 0, got[0].Payload == nil)
		}
		if layout == "active" {
			continue
		}
		ref := e.current.Load().sortedSegments[0]
		original := ref.Segment
		denied := errors.New("unavailable payload")
		ref.Segment = watchedSegment{Segment: original, deny: denied}
		none := WithScanFilter(metadata.NewFilterSet(metadata.Filter{Key: "k", Operator: metadata.OpEqual, Value: metadata.Int(-1)}))
		for range e.Scan(c, none) {
			t.Fatal("excluded record fetched")
		}
		n := 0
		for _, err := range e.Scan(c, filter, WithScanFields(MetadataField)) {
			require.NoError(t, err)
			n++
		}
		require.Equal(t, 2, n)
		for rec, err := range e.Scan(c, filter) {
			require.Nil(t, rec)
			require.ErrorIs(t, err, denied)
			n++
		}
		require.Equal(t, 3, n)
		ref.Segment = original
	}
	n := 0
	for rec, err := range e.Scan(c, WithScanFields(255)) {
		require.Nil(t, rec)
		require.ErrorIs(t, err, ErrInvalidArgument)
		n++
	}
	require.Equal(t, 1, n)
}

func TestScanLateCancel(t *testing.T) {
	c, cancel := context.WithCancel(t.Context())
	defer cancel()
	e := scanDB(t)
	_, err := e.Insert(c, []float32{1}, nil, nil)
	require.NoError(t, err)
	require.NoError(t, e.Commit(c))
	ref := e.current.Load().sortedSegments[0]
	ref.Segment = watchedSegment{Segment: ref.Segment, after: cancel}
	n := 0
	for rec, err := range e.Scan(c) {
		require.Nil(t, rec)
		require.ErrorIs(t, err, context.Canceled)
		n++
	}
	require.Equal(t, 1, n)
	require.Empty(t, e.readPins)
}

func TestScanPages(t *testing.T) {
	c := t.Context()
	e := scanDB(t)
	vectors := make([][]float32, 520)
	for i := range vectors {
		vectors[i] = []float32{float32(i)}
	}
	ids, err := e.BatchInsertDeferred(c, vectors, nil, nil)
	require.NoError(t, err)
	require.NoError(t, e.Commit(c))
	for range e.Scan(c) {
		break
	}
	require.Empty(t, e.readPins)
	count := 0
	for rec, err := range e.Scan(c) {
		require.NoError(t, err)
		require.Equal(t, ids[count], rec.ID)
		require.Equal(t, vectors[count], rec.Vector)
		count++
		if count != 1 {
			continue
		}
		require.NoError(t, e.Delete(c, ids[256]))
		added, err := e.Insert(c, []float32{999}, nil, nil)
		require.NoError(t, err)
		require.NoError(t, e.Commit(c))
		var inner []model.ID
		for row, err := range e.Scan(c, WithScanFields(IDField)) {
			require.NoError(t, err)
			inner = append(inner, row.ID)
			if len(inner) == 1 {
				require.NoError(t, e.Compact([]model.SegmentID{1, 2}, 1))
				require.NoError(t, e.Vacuum(c))
				require.NoError(t, e.Close())
				require.DirExists(t, e.cacheRoot)
			}
		}
		require.Len(t, inner, len(ids))
		require.NotContains(t, inner, ids[256])
		require.Equal(t, added, inner[len(inner)-1])
	}
	require.Equal(t, len(ids), count)
	require.Empty(t, e.readPins)
	require.NoDirExists(t, e.cacheRoot)
	require.Nil(t, e.current.Load())
	require.Nil(t, e.pkIndex)
	for _, err := range e.Scan(c) {
		require.ErrorIs(t, err, ErrClosed)
	}
}

func TestExtremeKeys(t *testing.T) {
	c := t.Context()
	e := scanDB(t)
	id, err := e.Insert(c, []float32{1}, nil, nil)
	require.NoError(t, err)
	for _, missing := range []model.ID{0, 1 << 63, math.MaxUint64} {
		_, err = e.Get(c, missing)
		require.ErrorIs(t, err, ErrNotFound)
		results, err := e.GetMany(c, []model.ID{missing, id}, IDField)
		require.NoError(t, err)
		require.Nil(t, results[0])
		require.Equal(t, id, results[1].ID)
		require.NoError(t, e.Delete(c, missing))
	}
	require.Equal(t, 1, e.Stats().RowCount)
}
