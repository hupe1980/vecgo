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

type faultStore struct {
	blobstore.BlobStore
	fail   string
	writes int
}

func (s *faultStore) Put(ctx context.Context, key string, b []byte) error {
	s.writes++
	if key == s.fail {
		return errors.New("publication interrupted")
	}
	return s.BlobStore.Put(ctx, key, b)
}
func (s *faultStore) Delete(ctx context.Context, key string) error {
	s.writes++
	if key == s.fail {
		return errors.New("delete interrupted")
	}
	return s.BlobStore.Delete(ctx, key)
}

func TestPublicationRetry(t *testing.T) {
	for _, key := range []string{"segment_2.bin", "segment_2.payload", "MANIFEST-000002.bin", "CURRENT"} {
		t.Run(key, func(t *testing.T) {
			ctx := context.Background()
			store := &faultStore{BlobStore: blobstore.NewMemoryStore()}
			db, err := OpenRemote(ctx, store, WithDimension(2), WithMetric(distance.MetricL2))
			require.NoError(t, err)
			defer db.Close()
			_, err = db.Insert(ctx, []float32{1, 2}, nil, nil)
			require.NoError(t, err)
			require.NoError(t, db.Commit(ctx))
			id, err := db.Insert(ctx, []float32{2, 3}, nil, []byte("two"))
			require.NoError(t, err)
			store.fail = key
			require.ErrorContains(t, db.Commit(ctx), "interrupted")
			require.EqualValues(t, 1, db.Stats().ManifestID)
			_, err = OpenRemote(ctx, store, WithVersion(2))
			require.Error(t, err)
			old, err := OpenRemote(ctx, store, WithTimestamp(time.Now()))
			require.NoError(t, err)
			require.Equal(t, 1, old.Stats().RowCount)
			require.NoError(t, old.Close())
			store.fail = ""
			require.NoError(t, db.Commit(ctx))
			require.NoError(t, db.Commit(ctx))
			next, err := OpenRemote(ctx, store, ReadOnly())
			require.NoError(t, err)
			defer next.Close()
			rec, err := next.Get(ctx, id)
			require.NoError(t, err)
			require.Equal(t, []byte("two"), rec.Payload)
			require.Equal(t, 2, next.Stats().RowCount)
			require.EqualValues(t, 2, next.Stats().ManifestID)
		})
	}
}

func TestVersionedDeletes(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	db, err := OpenLocal(ctx, dir, WithDimension(2), WithMetric(distance.MetricL2))
	require.NoError(t, err)
	ids, err := db.BatchInsertDeferred(ctx, [][]float32{{1, 0}, {0, 1}}, nil, [][]byte{[]byte("a"), []byte("b")})
	require.NoError(t, err)
	require.NoError(t, db.Commit(ctx))
	require.NoError(t, db.Delete(ctx, ids[1]))
	require.Equal(t, 1, db.Stats().RowCount)
	require.NoError(t, db.Commit(ctx))
	require.EqualValues(t, 2, db.Stats().ManifestID)
	require.NoError(t, db.Compact([]model.SegmentID{1}, 1))
	require.EqualValues(t, 3, db.Stats().ManifestID)
	require.NoError(t, db.Close())
	db, err = OpenLocal(ctx, dir, WithRetentionPolicy(RetentionPolicy{KeepVersions: 2}))
	require.NoError(t, err)
	defer db.Close()
	for version := uint64(1); version <= 3; version++ {
		rd, err := OpenLocal(ctx, dir, WithVersion(version))
		require.NoError(t, err)
		a, err := rd.Get(ctx, ids[0])
		require.NoError(t, err)
		require.Equal(t, "a", string(a.Payload))
		_, err = rd.Get(ctx, ids[1])
		if version == 1 {
			require.NoError(t, err)
		} else {
			require.ErrorIs(t, err, ErrNotFound)
		}
		require.NoError(t, rd.Close())
	}
	require.NoError(t, db.Vacuum(ctx))
	_, err = OpenLocal(ctx, dir, WithVersion(1))
	require.Error(t, err)
	rd, err := OpenLocal(ctx, dir, WithVersion(2))
	require.NoError(t, err)
	require.NoError(t, rd.Close())
	next, err := db.Insert(ctx, []float32{3, 3}, nil, nil)
	require.NoError(t, err)
	require.Greater(t, next, ids[1])
	require.NoError(t, db.Commit(ctx))
	rd, err = OpenLocal(ctx, dir, ReadOnly())
	require.NoError(t, err)
	defer rd.Close()
	_, err = rd.Get(ctx, next)
	require.NoError(t, err)
}

func TestReadOnlyMatrix(t *testing.T) {
	ctx := context.Background()
	store := &faultStore{BlobStore: blobstore.NewMemoryStore()}
	db, err := OpenRemote(ctx, store, WithDimension(2), WithMetric(distance.MetricL2))
	require.NoError(t, err)
	v := []float32{1, 0}
	id, err := db.Insert(ctx, v, nil, nil)
	require.NoError(t, err)
	require.NoError(t, db.Commit(ctx))
	require.NoError(t, db.Close())
	before := store.writes
	for _, opt := range []Option{ReadOnly(), WithVersion(1), WithTimestamp(time.Now())} {
		rd, err := OpenRemote(ctx, store, opt)
		require.NoError(t, err)
		_, err = rd.ApplyBatch(ctx, []BatchOp{{Type: OpDelete, ID: id}})
		require.ErrorIs(t, err, ErrReadOnly)
		_, err = rd.BatchInsert(ctx, [][]float32{v}, nil, nil)
		require.ErrorIs(t, err, ErrReadOnly)
		_, err = rd.BatchInsertDeferred(ctx, [][]float32{v}, nil, nil)
		require.ErrorIs(t, err, ErrReadOnly)
		completed, err := rd.BatchDelete(ctx, []model.ID{id})
		require.Zero(t, completed)
		require.ErrorIs(t, err, ErrReadOnly)
		require.ErrorIs(t, rd.Commit(ctx), ErrReadOnly)
		require.ErrorIs(t, rd.Compact([]model.SegmentID{1}, 1), ErrReadOnly)
		require.ErrorIs(t, rd.Vacuum(ctx), ErrReadOnly)
		_, err = rd.Get(ctx, id)
		require.NoError(t, err)
		require.NoError(t, rd.Close())
		require.ErrorIs(t, rd.Commit(ctx), ErrClosed)
	}
	require.Equal(t, before, store.writes)
}

func TestVacuumRetry(t *testing.T) {
	ctx := t.Context()
	store := &faultStore{BlobStore: blobstore.NewMemoryStore()}
	db, err := OpenRemote(ctx, store, WithDimension(2), WithMetric(distance.MetricL2), WithRetentionPolicy(RetentionPolicy{KeepVersions: 1}))
	require.NoError(t, err)
	defer db.Close()
	id, err := db.Insert(ctx, []float32{1, 2}, nil, []byte("retained"))
	require.NoError(t, err)
	require.NoError(t, db.Commit(ctx))
	require.NoError(t, db.Compact([]model.SegmentID{1}, 1))
	require.NoError(t, store.Put(ctx, "segment_1.bin.keep", []byte("external")))
	store.fail = "segment_1.bin"
	require.Error(t, db.Vacuum(ctx))
	store.fail = ""
	require.NoError(t, db.Vacuum(ctx))
	for _, name := range []string{"segment_1.bin", "segment_1.payload"} {
		_, err := store.Open(ctx, name)
		require.ErrorIs(t, err, blobstore.ErrNotFound)
	}
	b, err := store.Open(ctx, "segment_1.bin.keep")
	require.NoError(t, err)
	require.NoError(t, b.Close())
	rd, err := OpenRemote(ctx, store, ReadOnly())
	require.NoError(t, err)
	defer rd.Close()
	rec, err := rd.Get(ctx, id)
	require.NoError(t, err)
	require.Equal(t, "retained", string(rec.Payload))
}

func TestScanDuringPublication(t *testing.T) {
	ctx := t.Context()
	db, err := OpenLocal(ctx, t.TempDir(), WithDimension(2), WithMetric(distance.MetricL2))
	require.NoError(t, err)
	defer db.Close()
	ids, err := db.BatchInsert(ctx, [][]float32{{1, 0}, {2, 0}, {3, 0}}, nil, nil)
	require.NoError(t, err)
	var got []model.ID
	for rec, err := range db.Scan(ctx) {
		require.NoError(t, err)
		got = append(got, rec.ID)
		if len(got) == 1 {
			require.NoError(t, db.Commit(ctx))
			require.NoError(t, db.Delete(ctx, ids[2]))
			require.NoError(t, db.Commit(ctx))
			require.NoError(t, db.Compact([]model.SegmentID{1}, 1))
		}
	}
	require.Equal(t, ids, got)
	require.Equal(t, 2, db.Stats().RowCount)
}

func TestMaintenanceWaitCancellation(t *testing.T) {
	db, err := OpenLocal(t.Context(), t.TempDir(), WithMetric(distance.MetricL2), WithDimension(2))
	require.NoError(t, err)
	defer db.Close()
	require.NoError(t, db.beginMaintenance(t.Context()))
	defer db.endMaintenance()
	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Millisecond)
	defer cancel()
	require.ErrorIs(t, db.Commit(ctx), context.DeadlineExceeded)
}

type lostReplyStore struct {
	blobstore.BlobStore
	failProbe bool
	failed    bool
}

func (s *lostReplyStore) Put(ctx context.Context, key string, b []byte) error {
	if err := s.BlobStore.Put(ctx, key, b); err != nil {
		return err
	}
	if key == "CURRENT" {
		s.failed = true
		return errors.New("lost response")
	}
	return nil
}

func (s *lostReplyStore) Open(ctx context.Context, key string) (blobstore.Blob, error) {
	if key == "CURRENT" && s.failed && s.failProbe {
		return nil, errors.New("offline")
	}
	return s.BlobStore.Open(ctx, key)
}

func TestPublicationUnknown(t *testing.T) {
	for _, offline := range []bool{false, true} {
		ctx := t.Context()
		store := &lostReplyStore{BlobStore: blobstore.NewMemoryStore(), failProbe: offline}
		db, err := OpenRemote(ctx, store, WithDimension(2), WithMetric(distance.MetricL2))
		require.NoError(t, err)
		id, err := db.Insert(ctx, []float32{1, 2}, nil, []byte("published"))
		require.NoError(t, err)
		require.ErrorIs(t, db.Commit(ctx), ErrPublicationUnknown)
		require.ErrorIs(t, db.Delete(ctx, id), ErrPublicationUnknown)
		require.ErrorIs(t, db.Commit(ctx), ErrPublicationUnknown)
		require.ErrorIs(t, db.Vacuum(ctx), ErrPublicationUnknown)
		require.NoError(t, db.Close())
		reader, err := OpenRemote(ctx, store.BlobStore, ReadOnly())
		require.NoError(t, err)
		got, err := reader.Get(ctx, id)
		require.NoError(t, err)
		require.Equal(t, "published", string(got.Payload))
		require.NoError(t, reader.Close())
	}
}
