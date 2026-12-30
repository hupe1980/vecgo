package engine

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

type editStore struct {
	blobstore.BlobStore
	before, after func(string) error
}

func (s *editStore) Put(ctx context.Context, key string, b []byte) error {
	if s.before != nil {
		if err := s.before(key); err != nil {
			return err
		}
	}
	if err := s.BlobStore.Put(ctx, key, b); err != nil {
		return err
	}
	if s.after != nil {
		return s.after(key)
	}
	return nil
}

func TestReplaceHistory(t *testing.T) {
	for _, mode := range []string{"normal", "retry", "timeout", "lost"} {
		t.Run(mode, func(t *testing.T) {
			ctx := t.Context()
			s := &editStore{BlobStore: blobstore.NewMemoryStore()}
			db, err := OpenRemote(ctx, s, WithDimension(1), WithMetric(distance.MetricL2), WithDiskANNThreshold(1), WithCompactionThreshold(100))
			require.NoError(t, err)
			defer db.Close()
			old, err := db.Insert(ctx, []float32{1}, nil, []byte("old"))
			require.NoError(t, err)
			require.NoError(t, db.Commit(ctx))
			var next model.ID
			// At this point compaction has already captured its committed inputs.
			s.before = func(key string) error {
				if key == "segment_3.bin" {
					var err error
					next, err = db.Replace(ctx, old, []float32{2}, nil, []byte("new"))
					return err
				}
				return nil
			}
			require.NoError(t, db.Compact([]model.SegmentID{1}, 1))
			require.NotZero(t, next)
			check := func(e *Engine, want model.ID, body string) {
				t.Helper()
				got, err := e.Search(ctx, []float32{1}, 2)
				require.NoError(t, err)
				require.Len(t, got, 1)
				require.Equal(t, want, got[0].ID)
				require.Equal(t, body, string(got[0].Payload))
			}
			check(db, next, "new")
			s.before = nil
			switch mode {
			case "retry":
				s.before = func(key string) error {
					if key == "segment_2.bin" {
						return errors.New("staging")
					}
					return nil
				}
			case "timeout":
				s.before = func(key string) error {
					if key == "CURRENT" {
						return context.DeadlineExceeded
					}
					return nil
				}
			case "lost":
				s.after = func(key string) error {
					if key == "CURRENT" {
						return errors.New("lost")
					}
					return nil
				}
			}
			ver, err := db.CommitVersion(ctx)
			if mode == "retry" {
				require.ErrorContains(t, err, "staging")
				require.Zero(t, ver)
				s.before = nil
				check(db, next, "new")
				ver, err = db.CommitVersion(ctx)
			}
			if mode == "lost" || mode == "timeout" {
				require.ErrorIs(t, err, ErrPublicationUnknown)
				require.Zero(t, ver)
				_, err = db.Replace(ctx, next, []float32{3}, nil, nil)
				require.ErrorIs(t, err, ErrPublicationUnknown)
			} else {
				require.NoError(t, err)
				require.EqualValues(t, 3, ver)
			}
			require.NoError(t, db.Close())
			for _, version := range []uint64{1, 2, 0} {
				opts := []Option{ReadOnly(), WithVerification()}
				if version != 0 {
					opts = append(opts, WithVersion(version))
				}
				rd, err := OpenRemote(ctx, s.BlobStore, opts...)
				require.NoError(t, err)
				if version > 0 || mode == "timeout" {
					check(rd, old, "old")
				} else {
					check(rd, next, "new")
				}
				require.NoError(t, rd.Close())
			}
		})
	}
}

func TestReplaceAutoFlush(t *testing.T) {
	ctx := t.Context()
	dir := t.TempDir()
	e, err := OpenLocal(ctx, dir, WithDimension(1), WithMetric(distance.MetricL2), WithFlushConfig(FlushConfig{MaxMemTableSize: 1}))
	require.NoError(t, err)
	defer e.Close()
	id, err := e.Insert(ctx, []float32{1}, nil, nil)
	require.NoError(t, err)
	require.Eventually(t, func() bool { return e.Stats().ManifestID == 1 }, 5*time.Second, time.Millisecond)
	next, err := e.Replace(ctx, id, []float32{2}, nil, nil)
	require.NoError(t, err)
	require.Eventually(t, func() bool { return e.Stats().ManifestID == 2 }, 5*time.Second, time.Millisecond)
	rd, err := OpenLocal(ctx, dir, ReadOnly(), WithVerification())
	require.NoError(t, err)
	defer rd.Close()
	rows, err := rd.Search(ctx, []float32{1}, 2)
	require.NoError(t, err)
	require.Len(t, rows, 1)
	require.Equal(t, next, rows[0].ID)
}
