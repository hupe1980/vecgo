package engine

import (
	"context"
	"errors"

	"testing"
	"time"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/lexical/bm25"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

func TestTableAdmission(t *testing.T) {
	ctx := t.Context()
	for _, tc := range []struct {
		name    string
		dim, mb int
	}{{"small", 128, 16}, {"wide", 1536, 128}} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			db, err := OpenLocal(ctx, dir, WithDimension(tc.dim), WithMetric(distance.MetricL2), WithMemoryLimit(int64(tc.mb)<<20))
			require.NoError(t, err)
			defer db.Close()
			before := db.Stats()
			p := make([]byte, 1<<20)
			id, err := db.Insert(ctx, make([]float32, tc.dim), nil, p)
			require.NoError(t, err)
			require.NoError(t, db.Commit(ctx))
			require.Zero(t, before.MemoryUsageBytes)
			rd, err := OpenLocal(ctx, dir, ReadOnly(), WithMemoryLimit(1))
			require.NoError(t, err)
			defer rd.Close()
			rec, err := rd.Get(ctx, id)
			require.NoError(t, err)
			require.Equal(t, p, rec.Payload)
		})
	}
	db, err := OpenLocal(ctx, t.TempDir(), WithDimension(2), WithMetric(distance.MetricL2), WithMemoryLimit(400<<10))
	require.NoError(t, err)
	defer db.Close()
	id, err := db.Insert(ctx, []float32{1, 2}, nil, make([]byte, 1<<20))
	require.NoError(t, err)
	require.GreaterOrEqual(t, db.Stats().MemoryUsageBytes, int64(1<<20))
	_, err = db.Insert(ctx, []float32{2, 3}, nil, nil)
	require.ErrorIs(t, err, ErrBackpressure)
	require.NoError(t, db.Commit(ctx))
	hits, err := db.Search(ctx, []float32{2, 3}, 10)
	require.NoError(t, err)
	require.Len(t, hits, 1)
	require.Equal(t, id, hits[0].ID)
}

type waitingStore struct {
	blobstore.BlobStore
	started, release chan struct{}
}

func (s waitingStore) Put(ctx context.Context, key string, b []byte) error {
	if key == "segment_1.bin" {
		close(s.started)
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-s.release:
		}
	}
	return s.BlobStore.Put(ctx, key, b)
}
func TestShutdownFlush(t *testing.T) {
	ctx := t.Context()
	s := waitingStore{blobstore.NewMemoryStore(), make(chan struct{}), make(chan struct{})}
	defer close(s.release)
	db, err := OpenRemote(ctx, s, WithMetric(distance.MetricL2), WithDimension(1), WithFlushConfig(FlushConfig{MaxMemTableSize: 1}))
	require.NoError(t, err)
	_, err = db.Insert(ctx, []float32{1}, nil, nil)
	require.NoError(t, err)
	select {
	case <-s.started:
	case <-time.After(5 * time.Second):
		t.Fatal("no automatic flush")
	}
	done := make(chan error, 1)
	go func() { done <- db.Close() }()
	select {
	case err := <-done:
		require.NoError(t, err)
	case <-time.After(2 * time.Second):
		t.Fatal("shutdown did not cancel flush")
	}
	names, err := s.List(ctx, "")
	require.NoError(t, err)
	require.Empty(t, names)
}

type textProbe struct {
	change       func()
	ids          map[model.ID]bool
	fail, closed bool
}

func (p *textProbe) Add(id model.ID, _ string) error {
	if p.ids == nil {
		p.ids = make(map[model.ID]bool)
	}
	p.ids[id] = true
	if p.fail {
		return errors.New("rejected text")
	}
	return nil
}
func (p *textProbe) Delete(id model.ID) error { delete(p.ids, id); return nil }
func (p *textProbe) Search(context.Context, string, int) ([]model.Candidate, error) {
	if p.change != nil {
		p.change()
	}
	return []model.Candidate{{ID: 1}, {ID: 2}}, nil
}
func (p *textProbe) Close() error { p.closed = true; return nil }
func TestHybridBoundary(t *testing.T) {
	ctx := t.Context()
	dir := t.TempDir()
	f := metadata.NewFilterSet(metadata.Filter{Key: "tenant", Operator: metadata.OpEqual, Value: metadata.String("A")})
	idx := &textProbe{change: func() {
		*f = *metadata.NewFilterSet(metadata.Filter{Key: "tenant", Operator: metadata.OpEqual, Value: metadata.String("B")})
	}}
	db, err := OpenLocal(ctx, dir, WithDimension(1), WithMetric(distance.MetricL2), WithLexicalIndex(idx, "text"))
	require.NoError(t, err)
	defer db.Close()
	for _, tenant := range []string{"B", "A"} {
		_, err = db.Insert(ctx, []float32{1}, metadata.Document{"tenant": metadata.String(tenant), "text": metadata.String("moon")}, nil)
		require.NoError(t, err)
	}
	hits, err := db.HybridSearch(ctx, []float32{0}, "moon", 1, 60, WithFilter(f))
	require.NoError(t, err)
	require.Len(t, hits, 1)
	require.Equal(t, model.ID(2), hits[0].ID)
	canceled, cancel := context.WithCancel(ctx)
	idx.change = cancel
	_, err = db.HybridSearch(canceled, []float32{0}, "moon", 1, 60)
	require.ErrorIs(t, err, context.Canceled)
	idx.fail = true
	_, err = db.Insert(ctx, []float32{2}, metadata.Document{"text": metadata.String("moon")}, nil)
	require.Error(t, err)
	require.Len(t, idx.ids, 2)
	require.NoError(t, db.Commit(ctx))
	bad := &textProbe{fail: true}
	_, err = OpenLocal(ctx, dir, ReadOnly(), WithLexicalIndex(bad, "text"))
	require.Error(t, err)
	require.True(t, bad.closed)
	var missing *bm25.MemoryIndex
	_, err = OpenLocal(ctx, dir, ReadOnly(), WithLexicalIndex(missing, "text"))
	require.ErrorIs(t, err, ErrInvalidArgument)
}

func TestProjectedRecovery(t *testing.T) {
	ctx := t.Context()
	s := &payloadMeter{BlobStore: blobstore.NewMemoryStore()}
	db, err := OpenRemote(ctx, s, WithDimension(1), WithMetric(distance.MetricL2))
	require.NoError(t, err)
	_, err = db.Insert(ctx, []float32{1}, metadata.Document{"text": metadata.String("moon")}, make([]byte, 128<<10))
	require.NoError(t, err)
	_, err = db.Insert(ctx, []float32{2}, metadata.Document{"text": metadata.String("sun")}, nil)
	require.NoError(t, err)
	require.NoError(t, db.Commit(ctx))
	require.NoError(t, db.Delete(ctx, 1))
	require.NoError(t, db.Commit(ctx))
	require.NoError(t, db.Close())
	read := func(opts ...Option) int64 {
		s.reads.Store(0)
		s.requested.Store(0)
		rd, err := OpenRemote(ctx, s, append(opts, ReadOnly(), WithCacheBlockSize(4096))...)
		require.NoError(t, err)
		require.NoError(t, rd.Close())
		require.EqualValues(t, 2*12, s.requested.Load())
		return s.reads.Load()
	}
	idx := &textProbe{}
	base := read()
	require.EqualValues(t, 1, base)
	require.Equal(t, base, read(WithLexicalIndex(idx, "text")))
	require.Equal(t, map[model.ID]bool{2: true}, idx.ids)
}
