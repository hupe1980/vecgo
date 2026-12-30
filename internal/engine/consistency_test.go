package engine

import (
	"context"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/manifest"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

func TestRestagedCompaction(t *testing.T) {
	ctx := t.Context()
	s := &faultStore{BlobStore: blobstore.NewMemoryStore()}
	db, err := OpenRemote(ctx, s, WithDimension(2), WithMetric(distance.MetricL2), WithDiskANNThreshold(1), WithCompactionThreshold(100))
	require.NoError(t, err)
	defer db.Close()
	for j := 1; j <= 2; j++ {
		for i := range 8 {
			_, err = db.Insert(ctx, []float32{float32(j), float32(i)}, nil, nil)
			require.NoError(t, err)
		}
		require.NoError(t, db.Commit(ctx))
	}
	s.fail = "MANIFEST-000003.bin"
	require.ErrorContains(t, db.Compact([]model.SegmentID{1}, 1), "interrupted")
	s.fail = ""
	require.NoError(t, db.Compact([]model.SegmentID{2}, 1))
	require.NoError(t, db.Delete(ctx, 1))
	require.NoError(t, db.Commit(ctx))
	require.NoError(t, db.Close())
	rd, err := OpenRemote(ctx, s)
	require.NoError(t, err)
	defer rd.Close()
	_, err = rd.Get(ctx, 1)
	require.ErrorIs(t, err, ErrNotFound)
	for id := model.ID(2); id <= 16; id++ {
		r, err := rd.Get(ctx, id)
		require.NoError(t, err)
		require.Equal(t, id, r.ID)
	}
}

func TestPayloadValidation(t *testing.T) {
	for _, layout := range []string{"flat", "graph"} {
		t.Run(layout, func(t *testing.T) {
			ctx := t.Context()
			dir := t.TempDir()
			db, err := OpenLocal(ctx, dir, WithDimension(2), WithMetric(distance.MetricL2), WithDiskANNThreshold(1))
			require.NoError(t, err)
			for i := range 8 {
				_, err = db.Insert(ctx, []float32{float32(i), 2}, nil, []byte("important"))
				require.NoError(t, err)
			}
			require.NoError(t, db.Commit(ctx))
			file := "segment_1.payload"
			if layout == "graph" {
				require.NoError(t, db.Compact([]model.SegmentID{1}, 1))
				file = "segment_3.payload"
			}
			require.NoError(t, db.Close())
			name := filepath.Join(dir, file)
			b, err := os.ReadFile(name)
			require.NoError(t, err)
			for _, edit := range []func([]byte){
				func(p []byte) { clear(p[:4]) },
				func(p []byte) { p[4] = 1 },
				func(p []byte) { binary.LittleEndian.PutUint64(p[12:], 1) },
				func(p []byte) { binary.LittleEndian.PutUint64(p[7*12:], math.MaxUint64) },
			} {
				bad := append([]byte(nil), b...)
				edit(bad)
				require.NoError(t, os.WriteFile(name, bad, 0600))
				rd, err := OpenLocal(ctx, dir)
				if err == nil {
					rd.Close()
				}
				require.ErrorIs(t, err, ErrCorrupt)
			}
		})
	}
}

type lazyStore struct{ blobstore.BlobStore }
type lazyBlob struct {
	blobstore.Blob
	s    blobstore.BlobStore
	name string
}

func (s lazyStore) Open(ctx context.Context, n string) (blobstore.Blob, error) {
	bb, e := s.BlobStore.Open(ctx, n)
	if e != nil {
		return nil, e
	}
	return lazyBlob{bb, s.BlobStore, n}, nil
}
func (l lazyBlob) ReadAt(ctx context.Context, p []byte, off int64) (int, error) {
	bb, e := l.s.Open(ctx, l.name)
	if e != nil {
		return 0, e
	}
	defer bb.Close()
	return bb.ReadAt(ctx, p, off)
}
func TestScanVacuum(t *testing.T) {
	ctx := t.Context()
	s := lazyStore{blobstore.NewMemoryStore()}
	db, err := OpenRemote(ctx, s, WithDimension(2), WithMetric(distance.MetricL2), WithRetentionPolicy(RetentionPolicy{KeepVersions: 1}), WithCompactionThreshold(100))
	require.NoError(t, err)
	defer db.Close()
	for i := range 2 {
		_, err = db.Insert(ctx, []float32{float32(i), 2}, nil, []byte("abc"))
		require.NoError(t, err)
	}
	require.NoError(t, db.Commit(ctx))
	count := 0
	for r, err := range db.Scan(ctx) {
		require.NoError(t, err)
		require.Equal(t, "abc", string(r.Payload))
		count++
		if count == 1 {
			require.NoError(t, db.Compact([]model.SegmentID{1}, 1))
			require.NoError(t, db.Vacuum(ctx))
			names, err := s.List(ctx, "segment_1.")
			require.NoError(t, err)
			require.Len(t, names, 2)
		}
	}
	require.Equal(t, 2, count)
	require.NoError(t, db.Vacuum(ctx))
	names, err := s.List(ctx, "segment_1.")
	require.NoError(t, err)
	require.Empty(t, names)
}

func TestExactCutoff(t *testing.T) {
	for _, metric := range []distance.Metric{distance.MetricL2, distance.MetricDot, distance.MetricCosine} {
		t.Run(metric.String(), func(t *testing.T) {
			ctx := t.Context()
			db, err := OpenLocal(ctx, t.TempDir(), WithDimension(2), WithMetric(metric), WithDiskANNThreshold(1))
			require.NoError(t, err)
			defer db.Close()
			q := []float32{1, 2}
			for i := range 80 {
				_, err = db.Insert(ctx, q, metadata.Document{"keep": metadata.Bool(i%2 == 0)}, nil)
				require.NoError(t, err)
			}
			require.NoError(t, db.Delete(ctx, 3))
			for i := range 3 {
				if i == 1 {
					require.NoError(t, db.Commit(ctx))
				}
				if i == 2 {
					require.NoError(t, db.Compact([]model.SegmentID{1}, 1))
				}
				rows, err := db.Search(ctx, q, 5, func(o *model.SearchOptions) { o.Exact = true }, WithFilter(metadata.NewFilterSet(metadata.Filter{Key: "keep", Operator: metadata.OpEqual, Value: metadata.Bool(true)})))
				require.NoError(t, err)
				var ids []model.ID
				for _, r := range rows {
					ids = append(ids, r.ID)
				}
				require.Equal(t, []model.ID{1, 5, 7, 9, 11}, ids, "layout %d", i)
			}
		})
	}
}

func TestMetadataAdmission(t *testing.T) {
	ctx := t.Context()
	db, err := OpenLocal(ctx, t.TempDir(), WithDimension(2), WithMetric(distance.MetricL2))
	require.NoError(t, err)
	defer db.Close()
	q := []float32{1, 2}
	for _, v := range []metadata.Value{{}, {Kind: metadata.KindString}, metadata.Float(math.NaN()), metadata.Array([]metadata.Value{{}})} {
		md := metadata.Document{"bad": v}
		_, err = db.ApplyBatch(ctx, []BatchOp{{Type: OpInsert, Vector: q}, {Type: OpInsert, Vector: q, Metadata: md}})
		require.ErrorIs(t, err, ErrInvalidArgument)
		_, err = db.Insert(ctx, q, md, nil)
		require.ErrorIs(t, err, ErrInvalidArgument)
		_, err = db.BatchInsertDeferred(ctx, [][]float32{q, q}, []metadata.Document{nil, md}, nil)
		require.ErrorIs(t, err, ErrInvalidArgument)
	}
	id, err := db.Insert(ctx, q, nil, nil)
	require.NoError(t, err)
	require.Equal(t, model.ID(1), id)
	require.NoError(t, db.Commit(ctx))
}

func TestVersionErrors(t *testing.T) {
	ctx := t.Context()
	s := blobstore.NewMemoryStore()
	_, err := OpenRemote(ctx, s, WithVersion(42))
	require.ErrorIs(t, err, ErrNotFound)
	require.NoError(t, manifest.NewStore(s).Save(ctx, &manifest.Manifest{ID: 1}))
	require.NoError(t, s.Delete(ctx, "MANIFEST-000002.bin"))
	_, err = OpenRemote(ctx, s, WithDimension(2), WithMetric(distance.MetricL2))
	require.ErrorIs(t, err, ErrCorrupt)
	files, err := s.List(ctx, "")
	require.NoError(t, err)
	require.Equal(t, []string{"CURRENT"}, files)
	require.NoError(t, s.Put(ctx, "MANIFEST-000002.bin", []byte("truncated")))
	_, err = OpenRemote(ctx, s, WithDimension(2), WithMetric(distance.MetricL2))
	require.ErrorIs(t, err, ErrCorrupt)
}

type countObserver struct {
	NoopMetricsObserver
	returned int
}

func (m *countObserver) OnSearch(_ time.Duration, _ string, _ int, n int, _ error) { m.returned = n }

func TestQueryAccounting(t *testing.T) {
	ctx := t.Context()
	metrics := new(countObserver)
	db, err := OpenLocal(ctx, t.TempDir(), WithDimension(2), WithMetric(distance.MetricL2), WithMetricsObserver(metrics))
	require.NoError(t, err)
	defer db.Close()
	_, err = db.BatchInsert(ctx, [][]float32{{1, 0}, {2, 0}}, nil, nil)
	require.NoError(t, err)
	var stats model.QueryStats
	collect := func(o *model.SearchOptions) { o.Stats = &stats }
	q := []float32{0, 0}
	_, err = db.Search(ctx, q, 2, WithNProbes(2), collect)
	require.NoError(t, err)
	require.Positive(t, stats.NodesVisited)
	require.Positive(t, stats.DistanceComputations)
	for i := range 2 {
		if i > 0 {
			require.NoError(t, db.Commit(ctx))
		}
		rows, err := db.SearchThreshold(ctx, q, 1, 2, collect)
		require.NoError(t, err)
		require.Len(t, rows, 1)
		require.Equal(t, len(rows), stats.CandidatesReturned)
		require.Equal(t, len(rows), metrics.returned)
		require.Positive(t, stats.NodesVisited)
		_, err = db.SearchThreshold(ctx, q, float32(math.NaN()), 2, collect)
		require.ErrorIs(t, err, ErrInvalidArgument)
		require.Zero(t, stats)
	}
}

func TestInvalidOptions(t *testing.T) {
	ctx := t.Context()
	for _, opt := range []Option{nil, WithCompactionThreshold(-1), WithMemoryLimit(-1)} {
		_, err := OpenLocal(ctx, t.TempDir(), WithDimension(2), WithMetric(distance.MetricDot), opt)
		require.ErrorIs(t, err, ErrInvalidArgument)
	}
	for _, m := range []distance.Metric{distance.MetricL2, distance.MetricDot, distance.MetricCosine} {
		db, err := OpenLocal(ctx, t.TempDir(), WithDimension(2), WithMetric(m))
		require.NoError(t, err)
		_, err = db.Search(ctx, []float32{1, 1}, 1, nil)
		require.ErrorIs(t, err, ErrInvalidArgument)
		for _, err := range db.Scan(ctx, nil) {
			require.ErrorIs(t, err, ErrInvalidArgument)
		}
		q := []float32{1e20, -1e20}
		_, ins := db.Insert(ctx, q, nil, nil)
		rows, err := db.Search(ctx, q, 1)
		if m == distance.MetricCosine {
			require.NoError(t, ins)
			require.NoError(t, err)
			require.Len(t, rows, 1)
			require.InDelta(t, 1, rows[0].Score, 1e-5)
		} else {
			require.ErrorIs(t, ins, ErrInvalidArgument)
			require.ErrorIs(t, err, ErrInvalidArgument)
		}
		require.NoError(t, db.Close())
	}
}
