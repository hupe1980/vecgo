package engine

import (
	"context"
	"errors"
	"math"
	"testing"
	"time"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

type batchProbe struct {
	textProbe
	add, remove func(model.ID) error
}

func (p *batchProbe) Add(id model.ID, text string) error {
	if err := p.textProbe.Add(id, text); err != nil {
		return err
	}
	if p.add != nil {
		return p.add(id)
	}
	return nil
}
func (p *batchProbe) Delete(id model.ID) error {
	if p.remove != nil {
		if err := p.remove(id); err != nil {
			return err
		}
	}
	return p.textProbe.Delete(id)
}

func progressDB(t *testing.T, idx *batchProbe, opts ...Option) (*Engine, string) {
	t.Helper()
	dir := t.TempDir()
	e, err := OpenLocal(t.Context(), dir, append([]Option{WithDimension(1), WithMetric(distance.MetricL2), WithLexicalIndex(idx, "text")}, opts...)...)
	require.NoError(t, err)
	t.Cleanup(func() { _ = e.Close() })
	return e, dir
}

func TestBatchPrefix(t *testing.T) {
	c := t.Context()
	stop := errors.New("stop")
	for at := 0; at < 5; at++ {
		p := &batchProbe{}
		e, dir := progressDB(t, p)
		op := BatchOp{Type: OpInsert, Vector: []float32{1}, Metadata: metadata.Document{"text": metadata.String("word")}}
		seed, err := e.ApplyBatch(c, []BatchOp{op, op})
		require.NoError(t, err)
		ops := []BatchOp{op, {Type: OpDelete, ID: seed[0]}, op, {Type: OpDelete, ID: seed[1]}, op}
		seen := 0
		next := func(model.ID) error {
			if seen == at {
				return stop
			}
			seen++
			return nil
		}
		p.add, p.remove = next, next
		ids, err := e.ApplyBatch(c, ops)
		require.ErrorIs(t, err, stop)
		require.Len(t, ids, at)
		require.Equal(t, at, cap(ids))
		p.add, p.remove = nil, nil
		rest, err := e.ApplyBatch(c, ops[len(ids):])
		require.NoError(t, err)
		all := append(ids, rest...)
		require.Len(t, all, 5)
		require.Zero(t, all[1])
		require.Zero(t, all[3])
		const want = 3
		require.Equal(t, want, e.Stats().RowCount)
		require.NoError(t, e.Commit(c))
		rd, err := OpenLocal(c, dir, ReadOnly())
		require.NoError(t, err)
		require.Equal(t, want, rd.Stats().RowCount)
		for _, id := range seed {
			_, err = rd.Get(c, id)
			require.ErrorIs(t, err, ErrNotFound)
		}
		for _, id := range []model.ID{all[0], all[2], all[4]} {
			require.NotZero(t, id)
			_, err = rd.Get(c, id)
			require.NoError(t, err)
		}
		require.NoError(t, rd.Close())
		ids, err = e.ApplyBatch(c, []BatchOp{op, {Type: OpType(255)}})
		require.ErrorIs(t, err, ErrInvalidArgument)
		require.Empty(t, ids)
		require.Equal(t, want, e.Stats().RowCount)
	}
}

func TestDeleteProgress(t *testing.T) {
	c := t.Context()
	for _, after := range []int{1, 2} {
		p := &batchProbe{}
		e, _ := progressDB(t, p)
		ids, err := e.BatchInsert(c, [][]float32{{1}, {2}, {3}}, nil, nil)
		require.NoError(t, err)
		ctx, cancel := context.WithCancel(c)
		p.remove = func(id model.ID) error {
			if id == model.ID(after) {
				cancel()
			}
			return nil
		}
		n, err := e.BatchDelete(ctx, ids)
		cancel()
		require.ErrorIs(t, err, context.Canceled)
		require.Equal(t, after, n)
		require.Equal(t, 3-after, e.Stats().RowCount)
		n, err = e.BatchDelete(c, append([]model.ID{99, 1, 1}, ids[n:]...))
		require.NoError(t, err)
		require.Equal(t, 6-after, n)
		require.Zero(t, e.Stats().RowCount)
		e.mu.Lock()
		done := make(chan error, 1)
		go func() { _, err := e.BatchDelete(ctx, ids); done <- err }()
		select {
		case err := <-done:
			e.mu.Unlock()
			require.ErrorIs(t, err, context.Canceled)
		case <-time.After(2 * time.Second):
			e.mu.Unlock()
			t.Fatal("pre-canceled delete waited for writer")
		}
	}
}

func TestBulkRollback(t *testing.T) {
	for _, deferred := range []bool{false, true} {
		for _, mode := range []string{"cancel", "fail", "limit"} {
			p := &batchProbe{}
			var opts []Option
			if mode == "limit" {
				opts = append(opts, WithMemoryLimit(400<<10))
			}
			e, dir := progressDB(t, p, opts...)
			ctx, cancel := context.WithCancel(t.Context())
			addErr, undoErr := errors.New("add"), errors.New("undo")
			p.add = func(id model.ID) error {
				if mode == "cancel" && id == 3 {
					cancel()
				}
				if mode == "fail" && id == 2 {
					return addErr
				}
				return nil
			}
			p.remove = func(id model.ID) error {
				if mode == "fail" && id == 1 {
					return undoErr
				}
				return nil
			}
			insert := e.BatchInsert
			if deferred {
				insert = e.BatchInsertDeferred
			}
			doc := metadata.Document{"text": metadata.String("word")}
			ids, err := insert(ctx, [][]float32{{1}, {2}, {3}}, []metadata.Document{doc, doc, doc}, nil)
			cancel()
			require.Empty(t, ids)
			switch mode {
			case "fail":
				require.ErrorIs(t, err, addErr)
				require.ErrorIs(t, err, undoErr)
			case "cancel":
				require.ErrorIs(t, err, context.Canceled)
				require.Empty(t, p.ids)
			case "limit":
				require.ErrorIs(t, err, ErrBackpressure)
			}
			require.Zero(t, e.Stats().RowCount)
			require.NoError(t, e.Commit(t.Context()))
			rd, err := OpenLocal(t.Context(), dir, ReadOnly())
			require.NoError(t, err)
			require.Zero(t, rd.Stats().RowCount)
			require.NoError(t, rd.Close())
		}
	}
}

func TestIDReservation(t *testing.T) {
	c := t.Context()
	e, dir := progressDB(t, &batchProbe{})
	e.lastID = math.MaxUint64 - 1
	ids, err := e.BatchInsert(c, [][]float32{{1}, {2}}, nil, nil)
	require.ErrorIs(t, err, ErrIDExhausted)
	require.Empty(t, ids)
	id, err := e.Insert(c, []float32{3}, nil, nil)
	require.NoError(t, err)
	require.Equal(t, model.ID(math.MaxUint64), id)
	require.NoError(t, e.Commit(c))
	require.NoError(t, e.Close())
	db, err := OpenLocal(c, dir)
	require.NoError(t, err)
	defer db.Close()
	_, err = db.Insert(c, []float32{1}, nil, nil)
	require.ErrorIs(t, err, ErrIDExhausted)
	r, err := db.Get(c, id)
	require.NoError(t, err)
	require.Equal(t, id, r.ID)
}

func TestPrefixPublication(t *testing.T) {
	c := t.Context()
	failure := errors.New("second insert denied")
	p := &batchProbe{add: func(id model.ID) error {
		if id == 2 {
			return failure
		}
		return nil
	}}
	e, dir := progressDB(t, p, WithFlushConfig(FlushConfig{MaxMemTableSize: 1}))
	op := BatchOp{Vector: []float32{1}, Metadata: metadata.Document{"text": metadata.String("doc")}}
	ids, err := e.ApplyBatch(c, []BatchOp{op, op})
	require.ErrorIs(t, err, failure)
	require.Equal(t, []model.ID{1}, ids)
	require.Eventually(t, func() bool { return e.Stats().ManifestID > 0 }, 5*time.Second, time.Millisecond)
	rd, err := OpenLocal(c, dir, ReadOnly())
	require.NoError(t, err)
	defer rd.Close()
	require.Equal(t, 1, rd.Stats().RowCount)
	_, err = rd.Get(c, ids[0])
	require.NoError(t, err)
}
