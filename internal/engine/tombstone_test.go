package engine

import (
	"cmp"
	"maps"
	"slices"
	"testing"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/lexical/bm25"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

// Use the application records as the reference. Repeated coordinates put
// ties across shards, storage layouts and versions of the same document.
func TestEditRanking(t *testing.T) {
	ctx, dir := t.Context(), t.TempDir()
	text := func() Option { return WithLexicalIndex(bm25.New(), "text") }
	db, err := OpenLocal(ctx, dir, WithDimension(1), WithMetric(distance.MetricL2), WithCompactionThreshold(100), WithDiskANNThreshold(1), text())
	require.NoError(t, err)
	defer db.Close()
	doc := metadata.Document{"text": metadata.String("shared")}
	live := make(map[model.ID]int)
	var originals []model.ID
	for i := range 192 {
		x := i % 17
		id, err := db.Insert(ctx, []float32{float32(x)}, doc, nil)
		require.NoError(t, err)
		originals = append(originals, id)
		live[id] = x
	}

	check := func(rd *Engine, records map[model.ID]int) {
		t.Helper()
		score := func(id model.ID) int { d := records[id] - 7; return d * d }
		want := slices.SortedFunc(maps.Keys(records), func(a, b model.ID) int {
			return cmp.Or(cmp.Compare(score(a), score(b)), cmp.Compare(a, b))
		})
		hits, err := rd.Search(ctx, []float32{7}, len(want)+1, func(o *model.SearchOptions) { o.Exact = true })
		require.NoError(t, err)
		require.Len(t, hits, len(want))
		for i, id := range want {
			require.Equal(t, id, hits[i].ID)
			require.Equal(t, float32(score(id)), hits[i].Score)
		}
		hits, err = rd.TextSearch(ctx, "shared", len(want)+1)
		require.NoError(t, err)
		got := make([]model.ID, len(hits))
		for i, row := range hits {
			got[i] = row.ID
		}
		require.ElementsMatch(t, want, got)
	}
	reopen := func(v uint64, records map[model.ID]int) {
		t.Helper()
		rd, err := OpenLocal(ctx, dir, WithVersion(v), WithVerification(), text())
		require.NoError(t, err)
		defer rd.Close()
		check(rd, records)
	}
	initial, err := db.CommitVersion(ctx)
	require.NoError(t, err)
	first := maps.Clone(live)
	for i, id := range originals {
		if i%3 == 0 {
			require.NoError(t, db.Delete(ctx, id))
			delete(live, id)
		}
	}
	check(db, live)
	deleted, err := db.CommitVersion(ctx)
	require.NoError(t, err)
	second := maps.Clone(live)
	for i, id := range originals {
		if i%3 != 1 {
			continue
		}
		next, err := db.Replace(ctx, id, []float32{7}, doc, nil)
		require.NoError(t, err)
		delete(live, id)
		live[next] = 7
	}
	check(db, live)
	require.NoError(t, db.Compact([]model.SegmentID{db.SegmentInfo()[0].ID}, 1))
	check(db, live)
	// Compaction can only publish committed data. Flushing also publishes edits.
	reopen(db.Stats().ManifestID, second)
	latest, err := db.CommitVersion(ctx)
	require.NoError(t, err)
	reopen(initial, first)
	reopen(deleted, second)
	reopen(latest, live)
}
