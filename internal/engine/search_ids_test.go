package engine

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

func TestSearchIDsSelection(t *testing.T) {
	ctx := t.Context()
	e := scanDB(t)
	q := []float32{0}
	var ids []model.ID
	for i := range 513 {
		id, err := e.Insert(ctx, []float32{float32(i % 2)}, nil, []byte("body"))
		require.NoError(t, err)
		ids = append(ids, id, math.MaxUint64, id)
	}
	require.NoError(t, e.Commit(ctx))
	ref := e.current.Load().sortedSegments[0]
	calls := 0
	ref.Segment = finalFetch{watchedSegment{Segment: ref.Segment, deny: errors.New("unexpected payload")}, func(rows []uint32) error {
		require.LessOrEqual(t, len(rows), 256)
		calls++
		return nil
	}}
	var st model.QueryStats
	opts := func(o *model.SearchOptions) {
		o.Stats = &st
		o.IncludeMetadata = false
		o.IncludePayload = false
	}
	for _, none := range [][]model.ID{nil, {}, {0, 514, math.MaxUint64}} {
		out, err := e.SearchIDs(ctx, q, none, 10, opts)
		require.NoError(t, err)
		require.Empty(t, out)
		require.Zero(t, calls)
		require.Zero(t, st.DistanceComputations)
	}
	hits, err := e.SearchIDs(ctx, q, ids, math.MaxInt, opts)
	require.NoError(t, err)
	require.Len(t, hits, 513)
	require.Equal(t, 3, calls)
	require.EqualValues(t, 513, st.DistanceComputations)
	require.Len(t, st.SegmentStats, 1)
	require.Equal(t, "exact", st.SegmentStats[0].IndexType)
	require.Equal(t, "supplied IDs", st.SegmentStats[0].Reason)
	for _, tc := range []struct {
		q []float32
		k int
	}{{nil, 1}, {q, 0}, {[]float32{float32(math.Inf(1))}, 1}} {
		_, err = e.SearchIDs(ctx, tc.q, nil, tc.k, opts)
		require.ErrorIs(t, err, ErrInvalidArgument)
		require.Equal(t, model.QueryStats{}, st)
	}
	_, err = e.SearchIDs(ctx, q, nil, 1, nil)
	require.ErrorIs(t, err, ErrInvalidArgument)
	require.NoError(t, e.Close())
	_, err = e.SearchIDs(ctx, q, nil, 1)
	require.ErrorIs(t, err, ErrClosed)
}

type alteredFetch struct {
	segment.Segment
	after func(*segment.SimpleRecordBatch)
}

func (s alteredFetch) FetchInto(ctx context.Context, rows []uint32, cols []string, a *segment.FetchArena) (*segment.SimpleRecordBatch, error) {
	b, err := s.Segment.FetchInto(ctx, rows, cols, a)
	if err == nil {
		s.after(b)
	}
	return b, err
}

func TestSearchIDsIntegrity(t *testing.T) {
	e := readFixture(t)
	ref := e.current.Load().sortedSegments[0]
	original := ref.Segment
	for _, change := range []func(*segment.SimpleRecordBatch){
		func(b *segment.SimpleRecordBatch) { b.IDs[0]++ },
		func(b *segment.SimpleRecordBatch) { b.IDs = nil },
		func(b *segment.SimpleRecordBatch) { b.Vectors = nil },
		func(b *segment.SimpleRecordBatch) { b.Vectors[0] = nil },
		func(b *segment.SimpleRecordBatch) { b.Vectors[0] = []float32{float32(math.NaN())} },
	} {
		ref.Segment = alteredFetch{original, change}
		var st model.QueryStats
		hits, err := e.SearchIDs(t.Context(), []float32{1}, []model.ID{1}, 1, func(o *model.SearchOptions) { o.Stats = &st })
		require.ErrorIs(t, err, ErrCorrupt)
		require.Nil(t, hits)
		require.Empty(t, e.readPins)
		require.Equal(t, model.QueryStats{}, st)
	}
	for _, cause := range []error{context.Canceled, errors.New("projection failed")} {
		ctx, cancel := context.WithCancel(t.Context())
		calls := 0
		ref.Segment = finalFetch{original, func([]uint32) error {
			calls++
			if calls == 1 {
				return nil
			}
			if cause == context.Canceled {
				cancel()
				return nil
			}
			return cause
		}}
		hits, err := e.SearchIDs(ctx, []float32{1}, []model.ID{1}, 1)
		cancel()
		require.Nil(t, hits)
		require.ErrorIs(t, err, cause)
		require.Empty(t, e.readPins)
	}
}

type wrongKey struct{ segment.Segment }

func (s wrongKey) FetchIDs(ctx context.Context, rows []uint32, keys []model.ID) error {
	if err := s.Segment.FetchIDs(ctx, rows, keys); err != nil {
		return err
	}
	keys[0]++
	return nil
}

func TestSearchIDsFilterIdentity(t *testing.T) {
	e := readFixture(t)
	ref := e.current.Load().sortedSegments[0]
	ref.Segment = wrongKey{ref.Segment}
	filter := metadata.NewFilterSet(metadata.Filter{Key: "text", Operator: metadata.OpEqual, Value: metadata.String("absent")})
	hits, err := e.SearchIDs(t.Context(), []float32{1}, []model.ID{1}, 1, WithFilter(filter))
	require.ErrorIs(t, err, ErrCorrupt)
	require.Nil(t, hits)
	require.Empty(t, e.readPins)
}
