package vecgo_test

import (
	"context"
	"fmt"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hupe1980/vecgo"
	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/lexical/bm25"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/stretchr/testify/require"
)

// The example is compiled by go test ./... and copied verbatim into both quickstarts.
func TestPublishedExample(t *testing.T) {
	read := func(file string) string {
		t.Helper()
		data, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		return strings.ReplaceAll(string(data), "\r\n", "\n")
	}
	_, program, _ := strings.Cut(read("examples/basic/main.go"), "\n")
	for _, file := range []string{"README.md", "site/content/quickstart.md"} {
		if !strings.Contains(read(file), "```go\n"+program+"```") {
			t.Errorf("sync %s with examples/basic/main.go", file)
		}
	}
}

type keepSegments struct{}

func (keepSegments) Pick([]vecgo.SegmentStats) *vecgo.CompactionTask { return nil }

func TestSharedPredicates(t *testing.T) {
	ctx := t.Context()
	db, err := vecgo.Open(ctx, vecgo.Local(t.TempDir()), vecgo.Create(2, vecgo.MetricL2), vecgo.WithCompactionPolicy(keepSegments{}))
	require.NoError(t, err)
	defer db.Close()
	q := []float32{1, 0}
	for _, org := range []string{"a", "b", "a"} {
		_, err := db.Insert(ctx, q, metadata.Document{"org": metadata.String(org), "active": metadata.Bool(true)}, nil)
		require.NoError(t, err)
	}
	_, err = db.Insert(ctx, q, metadata.Document{"org": metadata.String("a")}, nil)
	require.NoError(t, err)
	a := metadata.NewFilterSet(metadata.Filter{Key: "org", Operator: metadata.OpEqual, Value: metadata.String("a")})
	b := metadata.NewFilterSet(metadata.Filter{Key: "active", Operator: metadata.OpEqual, Value: metadata.Bool(true)})
	for i := range 2 {
		if i == 1 {
			require.NoError(t, db.Commit(ctx))
		}
		var found []vecgo.ID
		for r, err := range db.Scan(ctx, vecgo.WithScanFilter(a), vecgo.WithScanFilter(b)) {
			require.NoError(t, err)
			found = append(found, r.ID)
		}
		require.ElementsMatch(t, []vecgo.ID{1, 3}, found)
		hits, err := db.Search(ctx, q, 10, vecgo.WithFilter(a), vecgo.WithFilter(b), vecgo.WithoutData())
		require.NoError(t, err)
		require.Len(t, hits, 2)
		require.Equal(t, vecgo.ID(1), hits[0].ID)
		require.Equal(t, vecgo.ID(3), hits[1].ID)
		require.Equal(t, 1, a.Len())
	}
}

func TestBatchOwnership(t *testing.T) {
	vec := []float32{1, 2}
	data := []byte("x")
	values := []metadata.Value{metadata.Int(1)}
	doc := metadata.Document{"key": metadata.Array(values)}
	b := vecgo.NewWriteBatch()
	b.AddInsert(vec, doc, data)
	builder := vecgo.NewRecord(vec).WithMetadata("key", doc["key"]).WithPayload(data)
	rec := builder.Build()
	vec[0] = 10
	data[0] = 'y'
	values[0] = metadata.Int(9)
	builder.WithMetadata("key", metadata.Int(5))
	ctx := t.Context()
	policy := vecgo.RetentionPolicy{KeepVersions: 1}
	db, err := vecgo.Open(ctx, vecgo.Local(t.TempDir()), vecgo.Create(2, vecgo.MetricL2), vecgo.WithRetentionPolicy(policy))
	require.NoError(t, err)
	defer db.Close()
	ids, err := db.ApplyBatch(ctx, b)
	require.NoError(t, err)
	b.Clear()
	require.Zero(t, b.Len())
	rec.ID = ids[0]
	require.Equal(t, []float32{1, 2}, rec.Vector)
	require.Equal(t, []byte("x"), rec.Payload)
	require.Equal(t, metadata.Int(1), rec.Metadata["key"].A[0])
	got, err := db.Get(ctx, ids[0])
	require.NoError(t, err)
	require.Equal(t, rec, *got)
	require.NoError(t, db.Commit(ctx))
	b.AddDelete(ids[0])
	_, err = db.ApplyBatch(ctx, b)
	require.NoError(t, err)
	require.NoError(t, db.Commit(ctx))
	preview, err := db.PreviewVacuum(ctx, policy)
	require.NoError(t, err)
	require.True(t, preview.Versions[1].Reclaimable())
	require.False(t, preview.Files[0].Reclaimable())
}

func TestResumeBatch(t *testing.T) {
	c := t.Context()
	db, err := vecgo.Open(c, vecgo.Local(t.TempDir()), vecgo.Create(2, vecgo.MetricL2), vecgo.WithMemoryLimit(400<<10))
	require.NoError(t, err)
	defer db.Close()
	batch := vecgo.NewWriteBatch()
	for i := range 3 {
		batch.AddInsert([]float32{float32(i), 1}, nil, nil)
	}
	require.ErrorIs(t, batch.DiscardPrefix(-1), vecgo.ErrInvalidArgument)
	require.ErrorIs(t, batch.DiscardPrefix(4), vecgo.ErrInvalidArgument)
	require.Equal(t, 3, batch.Len())
	var ids []vecgo.ID
	for batch.Len() > 0 {
		done, err := db.ApplyBatch(c, batch)
		if err != nil {
			require.ErrorIs(t, err, vecgo.ErrBackpressure)
		}
		require.NotEmpty(t, done)
		ids = append(ids, done...)
		require.NoError(t, batch.DiscardPrefix(len(done)))
		require.NoError(t, db.Commit(c))
	}
	require.Len(t, ids, 3)
	require.Equal(t, 3, db.Stats().RowCount)
	for i, id := range ids {
		r, err := db.Get(c, id)
		require.NoError(t, err)
		require.Equal(t, float32(i), r.Vector[0])
	}
}

type flushBarrier struct {
	vecgo.NoopMetricsObserver
	calls             atomic.Int32
	published, resume chan struct{}
}

func (b *flushBarrier) OnFlush(_ time.Duration, _ int, _ uint64, _ error) {
	if b.calls.Add(1) == 1 {
		close(b.published)
		<-b.resume
	}
}

func TestCommitVersion(t *testing.T) {
	for name, backend := range map[string]vecgo.Backend{"local": vecgo.Local(t.TempDir()), "remote": vecgo.Remote(blobstore.NewMemoryStore())} {
		t.Run(name, func(t *testing.T) {
			ctx := t.Context()
			observer := &flushBarrier{published: make(chan struct{}), resume: make(chan struct{})}
			writer, err := vecgo.Open(ctx, backend, vecgo.Create(2, vecgo.MetricL2), vecgo.WithMetricsObserver(observer))
			require.NoError(t, err)
			defer writer.Close()
			defer func() {
				select {
				case <-observer.resume:
				default:
					close(observer.resume)
				}
			}()
			id, err := writer.Insert(ctx, []float32{1, 2}, nil, []byte("original"))
			require.NoError(t, err)
			type receipt struct {
				version uint64
				err     error
			}
			first := make(chan receipt, 1)
			go func() { v, e := writer.CommitVersion(ctx); first <- receipt{v, e} }()
			select {
			case <-observer.published:
			case <-time.After(5 * time.Second):
				t.Fatal("commit did not reach observer")
			}
			require.NoError(t, writer.Delete(ctx, id))
			second, err := writer.CommitVersion(ctx)
			require.NoError(t, err)
			require.EqualValues(t, 2, second)
			close(observer.resume)
			got := <-first
			require.NoError(t, got.err)
			require.EqualValues(t, 1, got.version)
			require.Equal(t, second, writer.Stats().ManifestID)
			require.EqualValues(t, 2, observer.calls.Load())
			require.NoError(t, writer.Compact([]vecgo.SegmentID{1}, 1))
			reader, err := vecgo.Open(ctx, backend, vecgo.WithVersion(got.version))
			require.NoError(t, err)
			defer reader.Close()
			rec, err := reader.Get(ctx, id)
			require.NoError(t, err)
			require.Equal(t, "original", string(rec.Payload))
			current, err := vecgo.Open(ctx, backend, vecgo.WithVersion(second))
			require.NoError(t, err)
			defer current.Close()
			_, err = current.Get(ctx, id)
			require.ErrorIs(t, err, vecgo.ErrNotFound)
		})
	}
}

func TestTextSearchViews(t *testing.T) {
	ctx := t.Context()
	backend := vecgo.Local(t.TempDir())
	open := func(options ...vecgo.Option) *vecgo.DB {
		db, err := vecgo.Open(ctx, backend, append(options, vecgo.WithLexicalIndex(bm25.New(), "text"))...)
		require.NoError(t, err)
		t.Cleanup(func() { _ = db.Close() })
		return db
	}
	db := open(vecgo.Create(2, vecgo.MetricL2), vecgo.WithDiskANNThreshold(1), vecgo.WithCompactionPolicy(keepSegments{}))
	scope := metadata.NewFilterSet(metadata.Filter{Key: "public", Operator: metadata.OpEqual, Value: metadata.Bool(true)})
	check := func(reader *vecgo.DB, want vecgo.ID) {
		t.Helper()
		var stats vecgo.QueryStats
		hits, err := reader.TextSearch(ctx, "SKU-42", 1, vecgo.WithFilter(scope), vecgo.WithVector(), vecgo.WithStats(&stats))
		require.NoError(t, err)
		require.Equal(t, "text", stats.Strategy)
		require.Len(t, hits, 1)
		require.Equal(t, want, hits[0].ID)
		require.Equal(t, []float32{float32(want), 1}, hits[0].Vector)
		require.Equal(t, "sku-42", hits[0].Metadata["text"].StringValue())
		require.Equal(t, "body", string(hits[0].Payload))
		hits[0].Vector[0] = 0
		clear(hits[0].Metadata)
		hits[0].Payload[0] = 0
		bare, err := reader.TextSearch(ctx, "sku-42", 1, vecgo.WithFilter(scope), vecgo.WithoutData())
		require.NoError(t, err)
		require.Len(t, bare, 1)
		require.Equal(t, want, bare[0].ID)
		require.Nil(t, bare[0].Payload)
		require.Nil(t, bare[0].Metadata)
	}
	for i := range 3 {
		text := "sku-42"
		if i == 0 {
			text = "sku-42 sku-42"
		}
		_, err := db.Insert(ctx, []float32{float32(i + 1), 1}, metadata.Document{"public": metadata.Bool(i != 0), "text": metadata.String(text)}, []byte("body"))
		require.NoError(t, err)
		if i == 1 {
			require.NoError(t, db.Commit(ctx))
		}
	}
	check(db, 2)
	version, err := db.CommitVersion(ctx)
	require.NoError(t, err)
	check(db, 2)
	require.NoError(t, db.Compact([]vecgo.SegmentID{1, 2}, 1))
	check(db, 2)
	require.NoError(t, db.Delete(ctx, 2))
	check(db, 3)
	require.NoError(t, db.Commit(ctx))
	require.NoError(t, db.Close())
	check(open(vecgo.ReadOnly()), 3)
	check(open(vecgo.WithVersion(version)), 2)
}

func ExampleDB_Replace() {
	ctx := context.Background()
	dir, err := os.MkdirTemp("", "vecgo-catalog-*")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(dir)
	db, err := vecgo.Open(ctx, vecgo.Local(dir), vecgo.Create(2, vecgo.MetricL2))
	if err != nil {
		panic(err)
	}
	defer db.Close()
	id, err := db.Insert(ctx, []float32{0, 1}, nil, []byte("original"))
	if err != nil {
		panic(err)
	}
	version, err := db.CommitVersion(ctx)
	if err != nil {
		panic(err)
	}
	next, err := db.Replace(ctx, id, []float32{1, 0}, nil, []byte("revised"))
	if err != nil {
		panic(err)
	}
	if err = db.Commit(ctx); err != nil {
		panic(err)
	}
	previous, err := vecgo.Open(ctx, vecgo.Local(dir), vecgo.WithVersion(version))
	if err != nil {
		panic(err)
	}
	defer previous.Close()
	for _, reader := range []*vecgo.DB{previous, db} {
		hits, err := reader.SearchIDs(ctx, []float32{1, 0}, []vecgo.ID{id, next}, 1)
		if err != nil {
			panic(err)
		}
		fmt.Println(string(hits[0].Payload), hits[0].Score)
	}
	// Output:
	// original 2
	// revised 0
}
