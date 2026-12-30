package vecgo_test

import (
	"os"
	"strings"
	"testing"

	"github.com/hupe1980/vecgo"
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
		require.Len(t, a.Filters, 1)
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
