package bm25

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/assert"
)

func TestMemoryIndex_Basic(t *testing.T) {
	ctx := context.Background()
	idx := New()
	assert.NotNil(t, idx)

	// Add docs
	docs := []struct {
		id   uint64
		text string
	}{
		{1, "the quick brown fox"},
		{2, "jumped over the lazy dog"},
		{3, "quick brown dogs"},
		{4, "fox and dog"},
	}

	for _, d := range docs {
		err := idx.Add(model.ID(d.id), d.text)
		assert.NoError(t, err)
	}

	// Search
	results, err := idx.Search(ctx, "fox", 10)
	assert.NoError(t, err)
	assert.NotEmpty(t, results)
	// Expect doc 1 and 4
	found := make(map[uint64]bool)
	for _, r := range results {
		pk := uint64(r.ID)
		found[pk] = true
		fmt.Printf("Doc %d Score: %f\n", pk, r.Score)
	}
	assert.True(t, found[1])
	assert.True(t, found[4])
}

func TestMemoryIndex_Delete(t *testing.T) {
	ctx := context.Background()
	idx := New()
	idx.Add(model.ID(1), "test content")
	idx.Add(model.ID(2), "other content")

	res, _ := idx.Search(ctx, "test", 10)
	assert.Len(t, res, 1)

	// Delete
	idx.Delete(model.ID(1))

	res, _ = idx.Search(ctx, "test", 10)
	assert.Len(t, res, 0)

	// Add back
	idx.Add(model.ID(1), "test content again")
	res, _ = idx.Search(ctx, "test", 10)
	assert.Len(t, res, 1)
}

func TestMemoryIndex_TypeOverflow(t *testing.T) {
	ctx := context.Background()
	idx := New()

	// Create a document with many repetitions
	var b strings.Builder
	for i := 0; i < 300; i++ {
		b.WriteString("word ")
	}
	idx.Add(model.ID(1), b.String())

	res, _ := idx.Search(ctx, "word", 1)
	assert.Len(t, res, 1)
	assert.True(t, res[0].Score > 0)
}

func TestMemoryIndex_MultiTerm(t *testing.T) {
	ctx := context.Background()
	idx := New()
	idx.Add(model.ID(1), "hello world")
	idx.Add(model.ID(2), "hello go")
	idx.Add(model.ID(3), "world")

	res, err := idx.Search(ctx, "hello", 10) // Should match doc 1 and 2
	assert.NoError(t, err)
	assert.Len(t, res, 2)
}

func TestMemoryIndex_Close(t *testing.T) {
	idx := New()
	assert.NoError(t, idx.Close())
}

func TestHeap_Logic(t *testing.T) {
	ctx := context.Background()
	idx := New()
	for i := 0; i < 20; i++ {
		idx.Add(model.ID(uint64(i)), "term")
	}

	// k=5, matches 20 docs. Heap will be full and pop/push will happen repeatedly.
	res, err := idx.Search(ctx, "term", 5)
	assert.NoError(t, err)
	assert.Len(t, res, 5)
}

func TestMemoryIndex_ContextCancellation(t *testing.T) {
	idx := New()
	// Add many docs to ensure we hit context check
	for i := 0; i < 1000; i++ {
		idx.Add(model.ID(uint64(i)), fmt.Sprintf("document %d with some keywords", i))
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel() // Cancel immediately

	_, err := idx.Search(ctx, "document keywords", 10)
	assert.ErrorIs(t, err, context.Canceled)
}

func TestMemoryIndex_Unicode(t *testing.T) {
	ctx := context.Background()
	idx := New()
	idx.Add(model.ID(1), "Héllo wörld 你好")
	idx.Add(model.ID(2), "HÉLLO test")

	// Should match case-insensitively
	res, err := idx.Search(ctx, "héllo", 10)
	assert.NoError(t, err)
	assert.Len(t, res, 2)
}

func TestMemoryIndex_DeleteEfficiency(t *testing.T) {
	idx := New()
	// Add docs with different terms
	idx.Add(model.ID(1), "alpha beta gamma")
	idx.Add(model.ID(2), "delta epsilon zeta")
	idx.Add(model.ID(3), "alpha delta")

	// Delete doc 1
	idx.Delete(model.ID(1))

	// Verify alpha still findable via doc 3
	ctx := context.Background()
	res, _ := idx.Search(ctx, "alpha", 10)
	assert.Len(t, res, 1)
	assert.Equal(t, model.ID(3), res[0].ID)

	// Verify beta and gamma no longer findable
	res, _ = idx.Search(ctx, "beta", 10)
	assert.Len(t, res, 0)
	res, _ = idx.Search(ctx, "gamma", 10)
	assert.Len(t, res, 0)
}

func TestPostingOrderOnReuse(t *testing.T) {
	idx := New()
	for i, term := range []string{"a", "a b", "a"} {
		assert.NoError(t, idx.Add(model.ID(i+1), term))
	}
	assert.NoError(t, idx.Delete(1))
	for _, want := range [][]model.ID{{2, 3}, {2, 4, 3}} {
		hits, err := idx.Search(t.Context(), "a b", 10)
		assert.NoError(t, err)
		var got []model.ID
		for _, hit := range hits {
			got = append(got, hit.ID)
		}
		assert.Equal(t, want, got)
		assert.NoError(t, idx.Add(4, "a b"))
	}
	_, err := idx.Search(t.Context(), "a", -1)
	assert.Error(t, err)
}

func TestFilteredRankingMatchesFullRanking(t *testing.T) {
	idx := New()
	ctx := t.Context()
	for i := range 160 {
		// Primary key order differs from posting order. Reuse slots to make
		// equal-score winners appear on both sides of the heap boundary.
		id := model.ID(160 - i)
		assert.NoError(t, idx.Add(id, []string{"tea", "coffee tea", "tea tea", "tea milk"}[i%4]))
	}
	for i := range 20 {
		assert.NoError(t, idx.Delete(model.ID(4*i+1)))
		assert.NoError(t, idx.Add(model.ID(200+i), "tea"))
	}
	all, err := idx.Search(ctx, "tea coffee", 200)
	assert.NoError(t, err)
	for _, step := range []model.ID{1, 2, 7, 100, 300} {
		for _, k := range []int{1, 5, 50, 180} {
			want := make([]model.Candidate, 0, k)
			for _, hit := range all {
				if hit.ID%step == 0 {
					want = append(want, hit)
				}
				if len(want) == k {
					break
				}
			}
			got, err := idx.SearchFiltered(ctx, "tea coffee", k, func(id model.ID) (bool, error) { return id%step == 0, nil })
			assert.NoError(t, err)
			assert.Equal(t, want, got, "step=%d k=%d", step, k)
		}
	}
}

func TestFilteredSkipsUncompetitiveHits(t *testing.T) {
	idx := New()
	for _, id := range []model.ID{4, 5, 6, 7, 1} {
		assert.NoError(t, idx.Add(id, "tea"))
	}
	var checked []model.ID
	got, err := idx.SearchFiltered(t.Context(), "tea", 1, func(id model.ID) (bool, error) {
		checked = append(checked, id)
		return id != 4, nil
	})
	assert.NoError(t, err)
	assert.Equal(t, []model.ID{4, 5, 1}, checked)
	if assert.Len(t, got, 1) {
		assert.Equal(t, model.ID(1), got[0].ID)
	}
}

func TestTextPrecision(t *testing.T) {
	idx := New()
	defer idx.Close()
	assert.NoError(t, idx.Add(1, strings.Repeat("moon ", 10000)))
	assert.NoError(t, idx.Add(2, strings.Repeat("moon ", 10001)))
	hits, err := idx.Search(t.Context(), "moon", 1)
	assert.NoError(t, err)
	if assert.Len(t, hits, 1) {
		assert.Equal(t, model.ID(2), hits[0].ID)
	}
	ctx, cancel := context.WithCancel(t.Context())
	_, err = idx.SearchFiltered(ctx, "moon", 2, func(model.ID) (bool, error) { cancel(); return true, nil })
	assert.ErrorIs(t, err, context.Canceled)
}
