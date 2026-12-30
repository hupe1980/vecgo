package engine

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"testing"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/internal/segment/diskann"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

func TestPlanningChoice(t *testing.T) {
	ctx := t.Context()
	e, err := OpenLocal(ctx, t.TempDir(), WithDimension(1), WithMetric(distance.MetricL2))
	require.NoError(t, err)
	defer e.Close()
	vectors := make([][]float32, 4096)
	docs := make([]metadata.Document, len(vectors))
	for i := range vectors {
		vectors[i] = []float32{float32(i % 256)}
		docs[i] = metadata.Document{"x": metadata.Int(int64(i % 256)), "price": metadata.Int(int64(i))}
	}
	ids, err := e.BatchInsertDeferred(ctx, vectors, docs, nil)
	require.NoError(t, err)
	require.NoError(t, e.Commit(ctx))
	small := metadata.Filter{Key: "x", Operator: metadata.OpIn, Value: metadata.Ints([]int{5, 5, -4, -3, -2, -1})}
	common := metadata.Filter{Key: "x", Operator: metadata.OpIn, Value: metadata.Ints([]int{3, 5, 7})}
	wide := metadata.Filter{Key: "price", Operator: metadata.OpGreaterEqual, Value: metadata.Int(0)}
	capPrice := metadata.Filter{Key: "price", Operator: metadata.OpLessThan, Value: metadata.Int(2048)}
	for _, deleted := range []bool{false, true} {
		if deleted {
			require.NoError(t, e.Delete(ctx, ids[5]))
		}
		for _, terms := range [][]metadata.Filter{{small, wide}, {wide, small}, {common, small, wide}, {wide, small, common}, {common, small}, {small, common}, {wide, small, capPrice, common}, {capPrice, common, wide, small}} {
			var st model.QueryStats
			hits, err := e.Search(ctx, []float32{4}, 32, WithFilter(metadata.NewFilterSet(terms...)), func(o *model.SearchOptions) { o.Stats = &st })
			require.NoError(t, err)
			var want []model.ID
			for i := 5; i < len(ids); i += 256 {
				if deleted && i == 5 || len(terms) == 4 && i >= 2048 {
					continue
				}
				want = append(want, ids[i])
			}
			require.Len(t, hits, len(want))
			for i, h := range hits {
				require.Equal(t, want[i], h.ID)
				require.Equal(t, float32(1), h.Score)
			}
			require.EqualValues(t, len(want), st.DistanceComputations)
			require.LessOrEqual(t, st.NodesVisited, int64(16))
		}
	}
}

func TestPlanningVisits(t *testing.T) {
	e := readFixture(t)
	ctx := t.Context()
	id, err := e.Insert(ctx, []float32{2}, metadata.Document{"text": metadata.String("rust")}, nil)
	require.NoError(t, err)
	var st model.QueryStats
	hits, err := e.SearchIDs(ctx, []float32{1}, []model.ID{1, 1, id, 0, 500, id}, 10, WithFilter(metadata.NewFilterSet(metadata.Filter{Key: "text", Operator: metadata.OpEqual, Value: metadata.String("teal")})), func(o *model.SearchOptions) { o.Stats = &st })
	require.NoError(t, err)
	require.Len(t, hits, 1)
	require.EqualValues(t, 1, hits[0].ID)
	require.EqualValues(t, 1, st.DistanceComputations)
	require.EqualValues(t, 2, st.NodesVisited)
	require.Len(t, st.SegmentStats, 2)
	for _, seg := range st.SegmentStats {
		require.EqualValues(t, 1, seg.NodesVisited)
	}
}

type stopProbe struct {
	segment.Segment
	afterKey           func() error
	afterMetadata      func()
	documents, vectors int
}

func (s *stopProbe) FetchIDs(ctx context.Context, rows []uint32, keys []model.ID) error {
	if err := s.Segment.FetchIDs(ctx, rows, keys); err != nil {
		return err
	}
	return s.afterKey()
}
func (s *stopProbe) MatchesMetadata(ctx context.Context, row uint32, f *metadata.FilterSet) (bool, error) {
	s.documents++
	ok, err := s.Segment.MatchesMetadata(ctx, row, f)
	s.afterMetadata()
	return ok, err
}
func (s *stopProbe) FetchInto(ctx context.Context, rows []uint32, cols []string, a *segment.FetchArena) (*segment.SimpleRecordBatch, error) {
	s.vectors++
	return s.Segment.FetchInto(ctx, rows, cols, a)
}

func TestPlanningStop(t *testing.T) {
	for _, stage := range []string{"key", "failure", "metadata"} {
		for _, kind := range []string{"scan", "text", "ids"} {
			t.Run(stage+"/"+kind, func(t *testing.T) {
				e := readFixture(t)
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				ref := e.current.Load().sortedSegments[0]
				want := context.Canceled
				if stage == "failure" {
					want = errors.New("key read failed")
				}
				s := &stopProbe{Segment: ref.Segment, afterKey: func() error {
					if stage == "failure" {
						return want
					}
					if stage == "key" {
						cancel()
					}
					return nil
				}, afterMetadata: func() {
					if stage == "metadata" {
						cancel()
					}
				}}
				ref.Segment = s
				f := metadata.NewFilterSet(metadata.Filter{Key: "text", Operator: metadata.OpEqual, Value: metadata.String("teal")})
				var st model.QueryStats
				opts := []func(*model.SearchOptions){WithFilter(f), func(o *model.SearchOptions) { o.Stats = &st }}
				var err error
				var rows []model.Candidate
				switch kind {
				case "scan":
					for r, cause := range e.Scan(ctx, WithScanFilter(f), WithScanFields(VectorField)) {
						require.Nil(t, r)
						err = cause
					}
				case "text":
					rows, err = e.TextSearch(ctx, "teal", 1, opts...)
				case "ids":
					rows, err = e.SearchIDs(ctx, []float32{1}, []model.ID{1}, 1, opts...)
				}
				require.ErrorIs(t, err, want)
				require.Empty(t, rows)
				require.Empty(t, e.readPins)
				require.Zero(t, st)
				if stage != "metadata" {
					require.Zero(t, s.documents)
				}
				require.Zero(t, s.vectors)
			})
		}
	}
}

func TestPlanningProjection(t *testing.T) {
	e := readFixture(t)
	ctx := t.Context()
	ref := e.current.Load().sortedSegments[0]
	original := ref.Segment
	for _, bad := range [][]float32{nil, {1, 2}, {float32(math.NaN())}, {float32(math.Inf(-1))}, {math.MaxFloat32}} {
		ref.Segment = alteredFetch{original, func(b *segment.SimpleRecordBatch) {
			if len(b.Vectors) > 0 {
				b.Vectors[0] = bad
			}
		}}
		rec, err := e.Get(ctx, 1, IDField)
		require.NoError(t, err)
		require.Nil(t, rec.Vector)
		rec, err = e.Get(ctx, 1, VectorField)
		require.ErrorIs(t, err, ErrCorrupt)
		require.Nil(t, rec)
		many, err := e.GetMany(ctx, []model.ID{1, 1})
		require.ErrorIs(t, err, ErrCorrupt)
		require.Nil(t, many)
		var terminal error
		for r, cause := range e.Scan(ctx, WithScanFields(VectorField)) {
			require.Nil(t, r)
			terminal = cause
		}
		require.ErrorIs(t, terminal, ErrCorrupt)
		var st model.QueryStats
		opts := []func(*model.SearchOptions){WithVector(), func(o *model.SearchOptions) { o.Stats = &st }}
		for _, op := range []string{"text", "hybrid", "vector"} {
			var hits []model.Candidate
			switch op {
			case "text":
				hits, err = e.TextSearch(ctx, "teal", 1, opts...)
			case "hybrid":
				hits, err = e.HybridSearch(ctx, []float32{1}, "teal", 1, 60, opts...)
			case "vector":
				hits, err = e.Search(ctx, []float32{1}, 1, opts...)
			}
			require.ErrorIs(t, err, ErrCorrupt, op)
			require.Nil(t, hits)
			require.Zero(t, st)
		}
		require.Empty(t, e.readPins)
	}
}

func TestPlanningStoredVector(t *testing.T) {
	for _, remote := range []bool{false, true} {
		f := recovery(t, remote, true)
		data := f.read(t, f.info.Path)
		h, err := diskann.DecodeHeader(data)
		require.NoError(t, err)
		binary.LittleEndian.PutUint32(data[h.VectorOffset:], math.Float32bits(float32(math.NaN())))
		require.NoError(t, f.store.Put(t.Context(), f.info.Path, data))
		e, err := f.open()
		require.NoError(t, err)
		defer e.Close()
		var damaged model.ID
		for _, id := range []model.ID{1, 3, 4, 5} {
			if loc, ok := e.pkIndex.Get(id); ok && loc.RowID == 0 {
				damaged = id
			}
		}
		require.NotZero(t, damaged)
		_, err = e.Get(t.Context(), damaged, MetadataField)
		require.NoError(t, err)
		rec, err := e.Get(t.Context(), damaged, VectorField)
		require.ErrorIs(t, err, ErrCorrupt)
		require.Nil(t, rec)
	}
}

func TestPlanningExtraColumn(t *testing.T) {
	e := readFixture(t)
	ref := e.current.Load().sortedSegments[0]
	ref.Segment = alteredFetch{ref.Segment, func(b *segment.SimpleRecordBatch) { b.Vectors = [][]float32{{1}, {2}} }}
	rec, err := e.Get(t.Context(), 1, PayloadField)
	require.ErrorIs(t, err, ErrCorrupt)
	require.Nil(t, rec)
	require.Empty(t, e.readPins)
}
