package engine

import (
	"context"
	"errors"
	"io"
	"runtime"
	"testing"
	"time"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/lexical/bm25"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

func TestGetProjection(t *testing.T) {
	ctx := t.Context()
	e := scanDB(t)
	doc := metadata.Document{"name": metadata.String("teal")}
	_, err := e.Insert(ctx, []float32{1}, doc, []byte("body"))
	require.NoError(t, err)
	for _, layout := range []string{"active", "flat", "graph"} {
		switch layout {
		case "flat":
			require.NoError(t, e.Commit(ctx))
		case "graph":
			require.NoError(t, e.Compact([]model.SegmentID{1}, 1))
		}
		for mask := range 8 {
			want := &model.Record{ID: 1}
			fields := []Field{IDField}
			if mask&1 != 0 {
				fields = append(fields, VectorField)
				want.Vector = []float32{1}
			}
			if mask&2 != 0 {
				fields = append(fields, MetadataField, MetadataField)
				want.Metadata = doc
			}
			if mask&4 != 0 {
				fields = append(fields, PayloadField)
				want.Payload = []byte("body")
			}
			got, err := e.Get(ctx, 1, fields...)
			require.NoError(t, err)
			require.Equal(t, want, got, layout)
		}
	}
	_, err = e.Get(ctx, 1, Field(100))
	require.ErrorIs(t, err, ErrInvalidArgument)
	_, err = e.Get(ctx, 99, IDField)
	require.ErrorIs(t, err, ErrNotFound)

	f := recovery(t, true, false)
	f.damage(t, f.payload(), -1)
	meter := &payloadMeter{BlobStore: f.store}
	rd, err := OpenRemote(ctx, meter, ReadOnly())
	require.NoError(t, err)
	defer rd.Close()
	meter.reads.Store(0)
	row, err := rd.Get(ctx, 3, MetadataField)
	require.NoError(t, err)
	require.NotEmpty(t, row.Metadata)
	require.Nil(t, row.Payload)
	require.Zero(t, meter.reads.Load())
	_, err = rd.Get(ctx, 3, PayloadField)
	require.ErrorIs(t, err, ErrCorrupt)
}

type finalFetch struct {
	segment.Segment
	before func([]uint32) error
}

func (s finalFetch) FetchInto(ctx context.Context, rows []uint32, cols []string, a *segment.FetchArena) (*segment.SimpleRecordBatch, error) {
	if err := s.before(rows); err != nil {
		return nil, err
	}
	return s.Segment.FetchInto(ctx, rows, cols, a)
}

func selectedRead(ctx context.Context, e *Engine, kind string) (*model.Record, error) {
	switch kind {
	case "Get":
		return e.Get(ctx, 1)
	case "GetMany":
		rs, err := e.GetMany(ctx, []model.ID{1, 1})
		if err != nil {
			if len(rs) > 0 {
				return rs[0], err
			}
			return nil, err
		}
		return rs[0], nil
	}
	var hits []model.Candidate
	var err error
	switch kind {
	case "SearchIDs":
		filter := metadata.NewFilterSet(metadata.Filter{Key: "text", Operator: metadata.OpEqual, Value: metadata.String("teal")})
		hits, err = e.SearchIDs(ctx, []float32{1}, []model.ID{1}, 1, WithFilter(filter), WithVector())
	case "Hybrid":
		hits, err = e.HybridSearch(ctx, []float32{1}, "teal", 1, 60, WithVector())
	default:
		hits, err = e.Search(ctx, []float32{1}, 1, WithVector())
	}
	if len(hits) == 0 {
		return nil, err
	}
	h := hits[0]
	if kind != "Hybrid" && h.Score != 0 || kind == "Hybrid" && h.Score != float32(2.0/61) {
		return nil, errors.New("changed score")
	}
	return &model.Record{ID: h.ID, Vector: h.Vector, Metadata: h.Metadata, Payload: h.Payload}, err
}

func readFixture(t *testing.T) *Engine {
	t.Helper()
	ctx := t.Context()
	e, err := OpenRemote(ctx, lazyStore{blobstore.NewMemoryStore()}, WithDimension(1), WithMetric(distance.MetricL2), WithLexicalIndex(bm25.New(), "text"), WithCompactionThreshold(100), WithRetentionPolicy(RetentionPolicy{KeepVersions: 1}))
	require.NoError(t, err)
	t.Cleanup(func() {
		if !e.closed.Load() {
			_ = e.Close()
		}
	})
	_, err = e.Insert(ctx, []float32{1}, metadata.Document{"text": metadata.String("teal")}, []byte("before"))
	require.NoError(t, err)
	require.NoError(t, e.Commit(ctx))
	return e
}

func TestIndependentReads(t *testing.T) {
	for _, kind := range []string{"Get", "GetMany", "Search", "SearchIDs", "Hybrid"} {
		t.Run(kind, func(t *testing.T) {
			ctx := t.Context()
			e := readFixture(t)
			root := e.cacheRoot
			started, resume := make(chan struct{}), make(chan struct{})
			defer func() {
				select {
				case <-resume:
				default:
					close(resume)
				}
			}()
			ref := e.current.Load().sortedSegments[0]
			ref.Segment = finalFetch{ref.Segment, func([]uint32) error {
				select {
				case <-started:
				default:
					close(started)
				}
				<-resume
				return nil
			}}
			type result struct {
				rec *model.Record
				err error
			}
			done := make(chan result, 1)
			go func() { r, err := selectedRead(ctx, e, kind); done <- result{r, err} }()
			select {
			case <-started:
			case got := <-done:
				t.Fatalf("returned before fetch: %v", got)
			case <-time.After(5 * time.Second):
				t.Fatal("read did not reach projection")
			}
			// Failure to release the read lock used to stall the writer here.
			wrote := make(chan error, 1)
			go func() { wrote <- e.Delete(ctx, 1) }()
			select {
			case err := <-wrote:
				require.NoError(t, err)
			case <-time.After(5 * time.Second):
				t.Fatal("writer blocked by final fetch")
			}
			_, err := e.Insert(ctx, []float32{2}, nil, []byte("after"))
			require.NoError(t, err)
			require.NoError(t, e.Commit(ctx))
			require.NoError(t, e.Compact([]model.SegmentID{1}, 1))
			_, err = e.Get(ctx, 1)
			require.ErrorIs(t, err, ErrNotFound)
			preview, err := e.PreviewVacuum(ctx, e.retentionPolicy)
			require.NoError(t, err)
			pinned := 0
			for _, file := range preview.Files {
				if file.Name == "segment_1.bin" || file.Name == "segment_1.payload" {
					require.Equal(t, 1, file.Pins)
					require.False(t, file.Reclaimable())
					pinned++
				}
			}
			require.Equal(t, 2, pinned)
			require.NoError(t, e.Vacuum(ctx))
			require.NoError(t, e.Close())
			require.DirExists(t, root)
			close(resume)
			got := <-done
			require.NoError(t, got.err)
			require.Equal(t, &model.Record{ID: 1, Vector: []float32{1}, Metadata: metadata.Document{"text": metadata.String("teal")}, Payload: []byte("before")}, got.rec)
			require.Empty(t, e.readPins)
			require.NoDirExists(t, root)
		})
	}
}

func TestUniqueReads(t *testing.T) {
	ctx := t.Context()
	e := scanDB(t)
	for i := range 300 {
		_, err := e.Insert(ctx, []float32{float32(i)}, nil, []byte{byte(i)})
		require.NoError(t, err)
	}
	require.NoError(t, e.Commit(ctx))
	ref := e.current.Load().sortedSegments[0]
	counts := make([]int, 300)
	ref.Segment = finalFetch{ref.Segment, func(rows []uint32) error {
		require.LessOrEqual(t, len(rows), 256)
		for _, row := range rows {
			counts[row]++
		}
		return nil
	}}
	ids := []model.ID{0, 301}
	for range 3 {
		for i := 300; i > 0; i-- {
			ids = append(ids, model.ID(i))
		}
	}
	for range 512 {
		ids = append(ids, 257)
	}
	result, err := e.GetMany(ctx, ids, PayloadField)
	require.NoError(t, err)
	require.Len(t, result, len(ids))
	require.Nil(t, result[0])
	require.Nil(t, result[1])
	for i, id := range ids[2:] {
		require.Equal(t, id, result[i+2].ID)
		require.Equal(t, []byte{byte(id - 1)}, result[i+2].Payload)
	}
	for _, n := range counts {
		require.Equal(t, 1, n)
	}
}

func TestReadOwnership(t *testing.T) {
	ctx := t.Context()
	e := scanDB(t)
	_, err := e.Insert(ctx, []float32{6}, metadata.Document{"tags": metadata.Strings([]string{"teal"})}, []byte("body"))
	require.NoError(t, err)
	for _, layout := range []string{"active", "flat", "graph"} {
		switch layout {
		case "flat":
			require.NoError(t, e.Commit(ctx))
		case "graph":
			require.NoError(t, e.Compact([]model.SegmentID{1}, 1))
		}
		rows, err := e.GetMany(ctx, []model.ID{1, 1})
		require.NoError(t, err)
		rows[0].Payload[0] = 'x'
		rows[0].Metadata["tags"].A[0] = metadata.String("changed")
		rows[0].Vector[0] = 0
		hits, err := e.Search(ctx, []float32{6}, 1, WithVector())
		require.NoError(t, err)
		hits[0].Payload[0] = 'x'
		again, err := e.Get(ctx, 1)
		require.NoError(t, err)
		require.Equal(t, "body", string(again.Payload))
		require.Equal(t, []float32{6}, again.Vector)
		require.Equal(t, "teal", again.Metadata["tags"].A[0].StringValue())
		require.Equal(t, again, rows[1])
	}
}

func TestReadRelease(t *testing.T) {
	for _, kind := range []string{"Get", "GetMany", "Search", "SearchIDs", "Hybrid"} {
		e := readFixture(t)
		ref := e.current.Load().sortedSegments[0]
		original := ref.Segment
		for _, cause := range []error{context.Canceled, io.ErrClosedPipe} {
			ctx, cancel := context.WithCancel(t.Context())
			ref.Segment = finalFetch{original, func([]uint32) error {
				if errors.Is(cause, context.Canceled) {
					cancel()
					return nil
				}
				return cause
			}}
			rec, err := selectedRead(ctx, e, kind)
			cancel()
			require.Nil(t, rec)
			require.ErrorIs(t, err, cause)
			require.Empty(t, e.readPins)
		}
	}
}

func TestMembershipReads(t *testing.T) {
	ctx := t.Context()
	e := readFixture(t)
	ref := e.current.Load().sortedSegments[0]
	denied := errors.New("unexpected physical row access")
	ref.Segment = finalFetch{ref.Segment, func([]uint32) error { return denied }}
	r, err := e.Get(ctx, 1, IDField)
	require.NoError(t, err)
	require.Equal(t, &model.Record{ID: 1}, r)
	rs, err := e.GetMany(ctx, []model.ID{1, 2, 1}, IDField, IDField)
	require.NoError(t, err)
	require.Equal(t, []*model.Record{{ID: 1}, nil, {ID: 1}}, rs)
	rs[0].ID = 10
	require.EqualValues(t, 1, rs[2].ID)
	_, err = e.Get(ctx, 1, IDField, PayloadField)
	require.ErrorIs(t, err, denied)
	_, err = e.Insert(ctx, []float32{2}, nil, nil)
	require.NoError(t, err)
	var keys []model.ID
	for r, err := range e.Scan(ctx, WithScanFields(IDField)) {
		require.NoError(t, err)
		require.Empty(t, e.readPins, "ID-only scans must not retain segment files")
		keys = append(keys, r.ID)
		if r.ID == 1 {
			require.NoError(t, e.Delete(ctx, 2))
			require.NoError(t, e.Close())
		}
	}
	require.Equal(t, []model.ID{1, 2}, keys)
}

func TestBatchStats(t *testing.T) {
	old := runtime.GOMAXPROCS(2)
	defer runtime.GOMAXPROCS(old)
	ctx := t.Context()
	e := readFixture(t)
	ref := e.current.Load().sortedSegments[0]
	joined, release := make(chan struct{}, 2), make(chan struct{})
	ref.Segment = finalFetch{ref.Segment, func([]uint32) error {
		joined <- struct{}{}
		<-release
		return nil
	}}
	var stats model.QueryStats
	opt := func(o *model.SearchOptions) { o.Stats = &stats }
	done := make(chan error, 1)
	go func() {
		_, err := e.BatchSearch(ctx, [][]float32{{1}, {2}}, 1, opt)
		done <- err
	}()
	for range 2 {
		select {
		case <-joined:
		case err := <-done:
			t.Fatalf("batch returned before both fetches: %v", err)
		case <-time.After(5 * time.Second):
			close(release)
			<-done
			t.Fatal("stats serialized batch workers")
		}
	}
	close(release)
	require.NoError(t, <-done)
	require.Equal(t, 1, stats.CandidatesReturned)
	_, err := e.BatchSearch(ctx, [][]float32{{1}, nil}, 1, opt)
	require.ErrorIs(t, err, ErrInvalidArgument)
	require.Equal(t, model.QueryStats{}, stats)
}

func TestSearchIDsPayload(t *testing.T) {
	ctx := t.Context()
	f := recovery(t, true, true)
	meter := &payloadMeter{BlobStore: f.store}
	rd, err := OpenRemote(ctx, meter, ReadOnly(), WithBlockCacheSize(0), WithDiskCacheSize(0))
	require.NoError(t, err)
	defer rd.Close()
	meter.reads.Store(0)
	meter.fail.Store(true)
	q := []float32{3, 2}
	ids := []model.ID{3, 3, 2, 4, 0}
	hits, err := rd.SearchIDs(ctx, q, ids, 1, func(o *model.SearchOptions) { o.IncludeMetadata = false; o.IncludePayload = false })
	require.NoError(t, err)
	require.Len(t, hits, 1)
	require.EqualValues(t, 3, hits[0].ID)
	require.Zero(t, meter.reads.Load())
	hits, err = rd.SearchIDs(ctx, q, ids, 1)
	require.ErrorIs(t, err, io.ErrUnexpectedEOF)
	require.Nil(t, hits)
	require.Empty(t, rd.readPins)
	meter.fail.Store(false)
	hits, err = rd.SearchIDs(ctx, q, ids, 1, WithVector())
	require.NoError(t, err)
	require.Len(t, hits, 1)
	second, err := rd.SearchIDs(ctx, q, ids, 1, WithVector())
	require.NoError(t, err)
	clear(second[0].Metadata)
	clear(second[0].Payload)
	clear(second[0].Vector)
	require.Equal(t, []byte("teal"), hits[0].Payload)
	require.Equal(t, q, hits[0].Vector)
	require.Equal(t, metadata.Int(3), hits[0].Metadata["value"])
}

// Block the final field read after scoring. Cancellation must release the
// segment even if it is replaced and becomes reclaimable while we wait.
func TestSearchIDsCancelVacuum(t *testing.T) {
	ctx := t.Context()
	store := lazyStore{blobstore.NewMemoryStore()}
	db, err := OpenRemote(ctx, store, WithDimension(1), WithMetric(distance.MetricL2), WithRetentionPolicy(RetentionPolicy{KeepVersions: 1}), WithCompactionThreshold(100))
	require.NoError(t, err)
	defer db.Close()
	_, err = db.Insert(ctx, []float32{1}, nil, []byte("body"))
	require.NoError(t, err)
	require.NoError(t, db.Commit(ctx))
	ref := db.current.Load().sortedSegments[0]
	query, cancel := context.WithCancel(ctx)
	defer cancel()
	started := make(chan struct{})
	calls := 0
	ref.Segment = finalFetch{ref.Segment, func([]uint32) error {
		calls++
		if calls == 2 {
			close(started)
			<-query.Done()
			return query.Err()
		}
		return nil
	}}
	done := make(chan error, 1)
	go func() {
		hits, err := db.SearchIDs(query, []float32{1}, []model.ID{1}, 1)
		if len(hits) != 0 {
			err = errors.New("partial results")
		}
		done <- err
	}()
	select {
	case <-started:
	case err := <-done:
		t.Fatalf("returned before projection: %v", err)
	case <-time.After(5 * time.Second):
		t.Fatal("missing projection")
	}
	_, err = db.Replace(ctx, 1, []float32{2}, nil, []byte("new"))
	require.NoError(t, err)
	require.NoError(t, db.Commit(ctx))
	require.NoError(t, db.Compact([]model.SegmentID{1}, 1))
	require.NoError(t, db.Vacuum(ctx))
	names, err := store.List(ctx, "segment_1.")
	require.NoError(t, err)
	require.Len(t, names, 2)
	cancel()
	require.ErrorIs(t, <-done, context.Canceled)
	require.Empty(t, db.readPins)
	require.NoError(t, db.Vacuum(ctx))
	names, err = store.List(ctx, "segment_1.")
	require.NoError(t, err)
	require.Empty(t, names)
}
