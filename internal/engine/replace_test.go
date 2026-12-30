package engine

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/lexical/bm25"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

func TestReplaceConflict(t *testing.T) {
	ctx := t.Context()
	e := scanDB(t)
	q := []float32{2}
	old, err := e.Insert(ctx, q, nil, nil)
	require.NoError(t, err)
	for range 100 {
		start := make(chan struct{})
		type result struct {
			id  model.ID
			err error
		}
		ch := make(chan result, 2)
		for range 2 {
			go func(id model.ID) { <-start; key, err := e.Replace(ctx, id, q, nil, nil); ch <- result{key, err} }(old)
		}
		seen := false
		for r, err := range e.Scan(ctx) {
			require.NoError(t, err)
			require.False(t, seen)
			seen = true
			close(start)
			a, b := <-ch, <-ch
			if a.err != nil {
				a, b = b, a
			}
			require.NoError(t, a.err)
			require.Greater(t, a.id, old)
			require.ErrorIs(t, b.err, ErrNotFound)
			require.Zero(t, b.id)
			require.Equal(t, old, r.ID)
			old = a.id
		}
		require.True(t, seen)
		require.Equal(t, 1, e.Stats().RowCount)
		got, err := e.Get(ctx, old)
		require.NoError(t, err)
		require.Equal(t, q, got.Vector)
	}
	require.NoError(t, e.Commit(ctx))
}

func TestReplaceAdmission(t *testing.T) {
	ctx := t.Context()
	e := scanDB(t)
	q := []float32{1}
	old, err := e.Insert(ctx, q, nil, nil)
	require.NoError(t, err)
	for _, tc := range []struct {
		id  model.ID
		v   []float32
		err error
	}{{0, q, ErrInvalidArgument}, {old + 1, q, ErrNotFound}, {old, nil, ErrInvalidArgument}, {old, []float32{float32(math.NaN())}, ErrInvalidArgument}} {
		id, err := e.Replace(ctx, tc.id, tc.v, nil, nil)
		require.ErrorIs(t, err, tc.err)
		require.Zero(t, id)
	}
	require.EqualValues(t, 1, e.lastID)
	e.lastID = math.MaxUint64
	_, err = e.Replace(ctx, old, q, nil, nil)
	require.ErrorIs(t, err, ErrIDExhausted)
	e.lastID = uint64(old)
	e.lsn.Store(math.MaxUint64 - 2)
	next, err := e.Replace(ctx, old, q, nil, nil)
	require.NoError(t, err)
	_, err = e.Replace(ctx, next, q, nil, nil)
	require.ErrorIs(t, err, ErrIDExhausted)
	require.NoError(t, e.Commit(ctx))
	_, err = e.Get(ctx, next)
	require.NoError(t, err)
}

func TestReplaceRollback(t *testing.T) {
	q := []float32{1}
	primary, undo := errors.New("callback"), errors.New("cleanup")
	for _, mode := range []string{"add", "cancel", "delete", "double", "late"} {
		t.Run(mode, func(t *testing.T) {
			ctx := t.Context()
			dir := t.TempDir()
			idx := &mutableIndex{MemoryIndex: bm25.New()}
			e, err := OpenLocal(ctx, dir, WithDimension(1), WithMetric(distance.MetricL2), WithLexicalIndex(idx, "text"))
			require.NoError(t, err)
			defer e.Close()
			old, err := e.Insert(ctx, q, metadata.Document{"text": metadata.String("old")}, []byte("old"))
			require.NoError(t, err)
			edit, cancel := context.WithCancel(ctx)
			defer cancel()
			idx.add = func(id model.ID) error {
				switch mode {
				case "add":
					return primary
				case "cancel":
					cancel()
				}
				return nil
			}
			removed := 0
			idx.remove = func(id model.ID) error {
				if id == old {
					switch mode {
					case "late":
						cancel()
					case "delete", "double":
						return primary
					}
				} else {
					removed++
					if mode == "double" {
						return undo
					}
				}
				return nil
			}
			next, err := e.Replace(edit, old, []float32{2}, metadata.Document{"text": metadata.String("new")}, []byte("new"))
			want, word := old, "old"
			switch mode {
			case "late":
				require.NoError(t, err)
				require.Greater(t, next, old)
				want, word = next, "new"
			case "cancel":
				require.ErrorIs(t, err, context.Canceled)
			default:
				require.ErrorIs(t, err, primary)
			}
			if mode != "late" {
				require.Zero(t, next)
				require.Equal(t, 1, removed)
			}
			if mode == "double" {
				require.ErrorIs(t, err, undo)
			}
			if mode == "double" || mode == "delete" {
				require.ErrorIs(t, err, ErrLexicalUnavailable)
				_, err = e.TextSearch(ctx, word, 1)
				require.ErrorIs(t, err, ErrLexicalUnavailable)
				_, err = e.HybridSearch(ctx, q, word, 1, 60)
				require.ErrorIs(t, err, ErrLexicalUnavailable)
				_, err = e.Replace(ctx, old, q, nil, nil)
				require.ErrorIs(t, err, ErrLexicalUnavailable)
			} else {
				hits, err := e.TextSearch(ctx, "old new", 2)
				require.NoError(t, err)
				require.Len(t, hits, 1)
				require.Equal(t, want, hits[0].ID)
			}
			hits, err := e.Search(ctx, q, 3, func(o *model.SearchOptions) { o.Exact = true })
			require.NoError(t, err)
			require.Len(t, hits, 1)
			require.Equal(t, want, hits[0].ID)
			require.Equal(t, word, string(hits[0].Payload))
			require.NoError(t, e.Commit(ctx))
			rd, err := OpenLocal(ctx, dir, ReadOnly(), WithVerification(), WithLexicalIndex(bm25.New(), "text"))
			require.NoError(t, err)
			defer rd.Close()
			hits, err = rd.HybridSearch(ctx, q, word, 2, 60)
			require.NoError(t, err)
			require.Len(t, hits, 1)
			require.Equal(t, want, hits[0].ID)
			require.Equal(t, float32(2.0/61), hits[0].Score)
		})
	}
}
