package engine

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/lexical/bm25"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

type rankedIndex struct {
	textProbe
	hits  []model.Candidate
	limit int
}

func (idx *rankedIndex) Search(_ context.Context, _ string, k int) ([]model.Candidate, error) {
	idx.limit = k
	return idx.hits[:min(k, len(idx.hits))], nil
}

type uncheckedIndex struct{ *rankedIndex }

func (idx uncheckedIndex) SearchFiltered(_ context.Context, _ string, k int, _ func(model.ID) (bool, error)) ([]model.Candidate, error) {
	idx.limit = k
	return idx.hits, nil
}

func TestTextOwnership(t *testing.T) {
	ctx := t.Context()
	p := &rankedIndex{hits: []model.Candidate{{ID: 2, Score: 3, Approx: true, Vector: []float32{8}, Metadata: metadata.Document{"fake": metadata.Bool(true)}, Payload: []byte("fake")}, {ID: 1, Score: 3}}}
	e, err := OpenLocal(ctx, t.TempDir(), WithDimension(1), WithMetric(distance.MetricL2), WithLexicalIndex(p, "text"))
	require.NoError(t, err)
	defer e.Close()
	for i, body := range []string{"first", "second"} {
		_, err = e.Insert(ctx, []float32{float32(i + 1)}, metadata.Document{"text": metadata.String(body)}, []byte(body))
		require.NoError(t, err)
		require.NoError(t, e.Commit(ctx))
	}
	var st model.QueryStats
	for range 2 {
		hits, err := e.TextSearch(ctx, "term", math.MaxInt, func(o *model.SearchOptions) { o.IncludeVector = true; o.Stats = &st })
		require.NoError(t, err)
		require.Len(t, hits, 2)
		require.EqualValues(t, 2, hits[0].ID)
		require.EqualValues(t, 1, hits[1].ID)
		require.Equal(t, float32(3), hits[0].Score)
		require.False(t, hits[0].Approx)
		require.Equal(t, []float32{2}, hits[0].Vector)
		require.Equal(t, "second", hits[0].Metadata["text"].StringValue())
		require.Equal(t, "second", string(hits[0].Payload))
		require.Equal(t, "text", st.Strategy)
		require.Equal(t, 2, st.CandidatesReturned)
		require.NotContains(t, st.Explain(), "distances")
		clear(hits[0].Metadata)
		hits[0].Vector[0] = 0
		hits[0].Payload[0] = 0
	}
	hits, err := e.TextSearch(ctx, "term", 1, func(o *model.SearchOptions) { o.IncludeMetadata = false; o.IncludePayload = false })
	require.NoError(t, err)
	require.Len(t, hits, 1)
	require.Nil(t, hits[0].Metadata)
	require.Nil(t, hits[0].Vector)
	require.Nil(t, hits[0].Payload)
	for _, x := range []float64{math.Inf(1), math.NaN()} {
		p.hits[0].Score = float32(x)
		_, err = e.TextSearch(ctx, "term", 1)
		require.ErrorIs(t, err, ErrInvalidArgument)
	}
	_, err = e.TextSearch(ctx, "term", 0)
	require.ErrorIs(t, err, ErrInvalidArgument)
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	_, err = e.TextSearch(canceled, "term", 1)
	require.ErrorIs(t, err, context.Canceled)
	require.NoError(t, e.Close())
	_, err = e.TextSearch(ctx, "term", 1)
	require.ErrorIs(t, err, ErrClosed)
}

func TestTextEligibility(t *testing.T) {
	ctx := t.Context()
	for _, filtered := range []bool{false, true} {
		p := &rankedIndex{hits: []model.Candidate{{ID: 1}, {ID: 2}, {ID: 3}}}
		option := WithLexicalIndex(p, "text")
		if filtered {
			p.hits = []model.Candidate{{ID: 99}, {ID: 1}, {ID: 4}, {ID: 2}, {ID: 2}, {ID: 3}}
			option = WithLexicalIndex(uncheckedIndex{p}, "text")
		}
		e, err := OpenLocal(ctx, t.TempDir(), WithDimension(1), WithMetric(distance.MetricL2), option)
		require.NoError(t, err)
		defer e.Close()
		for _, tenant := range []string{"B", "A", "A", "A"} {
			_, err = e.Insert(ctx, []float32{1}, metadata.Document{"tenant": metadata.String(tenant), "text": metadata.String("word")}, nil)
			require.NoError(t, err)
		}
		require.NoError(t, e.Delete(ctx, 4))
		f := metadata.NewFilterSet(metadata.Filter{Key: "tenant", Operator: metadata.OpEqual, Value: metadata.String("A")})
		hits, err := e.TextSearch(ctx, "word", 2, WithFilter(f))
		require.NoError(t, err)
		require.Len(t, hits, 2)
		require.EqualValues(t, 2, hits[0].ID)
		require.EqualValues(t, 3, hits[1].ID)
		if filtered {
			require.Equal(t, 2, p.limit)
		} else {
			require.Equal(t, 3, p.limit)
		}
		hits, err = e.HybridSearch(ctx, []float32{1}, "word", 3, 60, WithFilter(f))
		require.NoError(t, err)
		require.Len(t, hits, 2)
		require.EqualValues(t, 2, hits[0].ID)
		require.EqualValues(t, 3, hits[1].ID)
	}
}

type mutableIndex struct {
	*bm25.MemoryIndex
	add, remove func(model.ID) error
	closed      int
	closeErr    error
}

func (idx *mutableIndex) Add(id model.ID, text string) error {
	if err := idx.MemoryIndex.Add(id, text); err != nil {
		return err
	}
	if idx.add != nil {
		return idx.add(id)
	}
	return nil
}
func (idx *mutableIndex) Delete(id model.ID) error {
	if err := idx.MemoryIndex.Delete(id); err != nil {
		return err
	}
	if idx.remove != nil {
		return idx.remove(id)
	}
	return nil
}
func (idx *mutableIndex) Close() error { idx.closed++; return idx.closeErr }

func TestTextSnapshot(t *testing.T) {
	ctx := t.Context()
	for _, deferred := range []bool{false, true} {
		dir := t.TempDir()
		idx := &mutableIndex{MemoryIndex: bm25.New()}
		e, err := OpenLocal(ctx, dir, WithDimension(1), WithMetric(distance.MetricL2), WithLexicalIndex(idx, "text"))
		require.NoError(t, err)
		defer e.Close()
		docs := []metadata.Document{{"text": metadata.String("other")}, {"text": metadata.String("needle")}}
		idx.add = func(model.ID) error { docs[1]["text"] = metadata.String("changed"); return nil }
		insert := e.BatchInsert
		if deferred {
			insert = e.BatchInsertDeferred
		}
		ids, err := insert(ctx, [][]float32{{1}, {1}}, docs, nil)
		require.NoError(t, err)
		check := func(db *Engine) {
			hits, err := db.TextSearch(ctx, "needle", 1)
			require.NoError(t, err)
			require.Len(t, hits, 1)
			require.Equal(t, ids[1], hits[0].ID)
			require.Equal(t, "needle", hits[0].Metadata["text"].StringValue())
		}
		check(e)
		require.NoError(t, e.Commit(ctx))
		reader, err := OpenLocal(ctx, dir, ReadOnly(), WithLexicalIndex(bm25.New(), "text"))
		require.NoError(t, err)
		check(reader)
		require.NoError(t, reader.Close())
		idx.remove = func(model.ID) error { ids[1] = 0; return nil }
		n, err := e.BatchDelete(ctx, ids)
		require.NoError(t, err)
		require.Equal(t, 2, n)
		require.Zero(t, e.Stats().RowCount)
		ops := []BatchOp{{Vector: []float32{1}, Metadata: docs[0]}, {Vector: []float32{2}, Metadata: docs[1]}}
		idx.add = func(model.ID) error { clear(ops); return nil }
		got, err := e.ApplyBatch(ctx, ops)
		require.NoError(t, err)
		require.Len(t, got, 2)
		require.NotZero(t, got[1])
	}
}

func TestTextFailure(t *testing.T) {
	ctx := t.Context()
	lost := errors.New("lost acknowledgement")
	fail := errors.New("failed add")
	q := []float32{1}
	doc := metadata.Document{"text": metadata.String("needle")}
	for _, mode := range []string{"delete", "add", "bulk"} {
		dir := t.TempDir()
		idx := &mutableIndex{MemoryIndex: bm25.New()}
		e, err := OpenLocal(ctx, dir, WithDimension(1), WithMetric(distance.MetricL2), WithLexicalIndex(idx, "text"))
		require.NoError(t, err)
		defer e.Close()
		id, err := e.Insert(ctx, q, doc, nil)
		require.NoError(t, err)
		idx.remove = func(id model.ID) error {
			if id <= 2 {
				return lost
			}
			return nil
		}
		idx.add = func(id model.ID) error {
			if mode == "add" || id == 3 {
				return fail
			}
			return nil
		}
		switch mode {
		case "delete":
			err = e.Delete(ctx, id)
		case "add":
			_, err = e.Insert(ctx, q, doc, nil)
		case "bulk":
			_, err = e.BatchInsert(ctx, [][]float32{q, q}, []metadata.Document{doc, doc}, nil)
		}
		if mode != "delete" {
			require.ErrorIs(t, err, fail)
		}
		require.ErrorIs(t, err, lost)
		require.ErrorIs(t, err, ErrLexicalUnavailable)
		_, err = e.TextSearch(ctx, "needle", 1)
		require.ErrorIs(t, err, ErrLexicalUnavailable)
		_, err = e.HybridSearch(ctx, q, "needle", 1, 60)
		require.ErrorIs(t, err, ErrLexicalUnavailable)
		hits, err := e.Search(ctx, q, 10)
		require.NoError(t, err)
		require.Len(t, hits, 1)
		require.Equal(t, id, hits[0].ID)
		require.NoError(t, e.Commit(ctx))
		require.NoError(t, e.Close())
		rd, err := OpenLocal(ctx, dir, ReadOnly(), WithLexicalIndex(bm25.New(), "text"))
		require.NoError(t, err)
		hits, err = rd.TextSearch(ctx, "needle", 10)
		require.NoError(t, err)
		require.Len(t, hits, 1)
		require.Equal(t, id, hits[0].ID)
		require.NoError(t, rd.Close())
	}
}

func TestTextCleanup(t *testing.T) {
	ctx := t.Context()
	store := blobstore.NewMemoryStore()
	e, err := OpenRemote(ctx, store, WithDimension(1), WithMetric(distance.MetricL2))
	require.NoError(t, err)
	_, err = e.TextSearch(ctx, "word", 1)
	require.ErrorIs(t, err, ErrInvalidArgument)
	require.ErrorContains(t, err, "WithLexicalIndex")
	_, err = e.Insert(ctx, []float32{1}, metadata.Document{"text": metadata.String("word")}, nil)
	require.NoError(t, err)
	require.NoError(t, e.Commit(ctx))
	require.NoError(t, e.Close())
	for _, dim := range []int{1, 2} {
		closeErr := errors.New("close failed")
		addErr := errors.New("rebuild failed")
		idx := &mutableIndex{MemoryIndex: bm25.New(), closeErr: closeErr, add: func(model.ID) error { return addErr }}
		_, err = OpenRemote(ctx, store, WithDimension(dim), WithLexicalIndex(idx, "text"))
		if dim == 1 {
			require.ErrorIs(t, err, addErr)
		} else {
			require.ErrorIs(t, err, ErrInvalidArgument)
		}
		require.ErrorIs(t, err, closeErr)
		require.Equal(t, 1, idx.closed)
	}
}
