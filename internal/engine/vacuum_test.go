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

type inventoryStore struct {
	*faultStore
	oldHead []byte
	fault   string
	cancel  context.CancelFunc
}

func (s *inventoryStore) List(ctx context.Context, prefix string) ([]string, error) {
	names, err := s.faultStore.List(ctx, prefix)
	if prefix == "MANIFEST-" && s.fault == "duplicate" {
		names = append(names, "MANIFEST-000002.bin")
	}
	if prefix == "segment_" {
		switch s.fault {
		case "list":
			return nil, errors.New("listing interrupted")
		case "duplicate file":
			names = append(names, "segment_3.bin")
		case "cancel":
			s.cancel()
		case "switch":
			err = s.BlobStore.Put(ctx, "CURRENT", s.oldHead)
		}
	}
	return names, err
}

func vacuumFixture(t *testing.T) (*Engine, *inventoryStore) {
	t.Helper()
	ctx := t.Context()
	s := &inventoryStore{faultStore: &faultStore{BlobStore: blobstore.NewMemoryStore()}}
	db, err := OpenRemote(ctx, s, WithDimension(2), WithMetric(distance.MetricL2), WithRetentionPolicy(RetentionPolicy{KeepVersions: 1}))
	require.NoError(t, err)
	_, err = db.Insert(ctx, []float32{1, 2}, nil, []byte("original"))
	require.NoError(t, err)
	require.NoError(t, db.Commit(ctx))
	s.oldHead = (recoveryFixture{store: s}).read(t, "CURRENT")
	require.NoError(t, db.Compact([]model.SegmentID{1}, 1))
	require.NoError(t, db.Close())
	db, err = OpenRemote(ctx, s, WithRetentionPolicy(RetentionPolicy{KeepVersions: 1}))
	require.NoError(t, err)
	t.Cleanup(func() { _ = db.Close() })
	return db, s
}

func TestVacuumInventory(t *testing.T) {
	for _, fault := range []string{"duplicate", "duplicate file", "list", "missing segment", "missing payload", "warm manifest", "trailing", "switch", "cancel"} {
		t.Run(fault, func(t *testing.T) {
			db, s := vacuumFixture(t)
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			s.fault, s.cancel = fault, cancel
			switch fault {
			case "missing segment":
				require.NoError(t, s.Delete(ctx, "segment_3.bin"))
			case "missing payload":
				require.NoError(t, s.Delete(ctx, "segment_3.payload"))
			case "warm manifest", "trailing":
				const key = "MANIFEST-000002.bin"
				b, err := s.Open(ctx, key)
				require.NoError(t, err)
				data := make([]byte, b.Size())
				if fault == "trailing" {
					_, err = b.ReadAt(ctx, data, 0)
					require.NoError(t, err)
					data = append(data, 0)
				}
				require.NoError(t, b.Close())
				require.NoError(t, s.Put(ctx, key, data))
			}
			before := s.writes
			err := db.Vacuum(ctx)
			require.Error(t, err)
			require.Equal(t, before, s.writes)
			if fault == "cancel" {
				require.ErrorIs(t, err, context.Canceled)
			}
		})
	}
}

func TestMissingCurrent(t *testing.T) {
	db, s := vacuumFixture(t)
	ctx := t.Context()
	require.NoError(t, db.Close())
	require.NoError(t, s.Delete(ctx, "CURRENT"))
	before := s.writes
	for _, opts := range [][]Option{{WithDimension(2), WithMetric(distance.MetricL2)}, {ReadOnly()}, {WithVersion(1)}, {WithTimestamp(time.Now())}} {
		rd, err := OpenRemote(ctx, s, opts...)
		if rd != nil {
			_ = rd.Close()
		}
		require.ErrorIs(t, err, ErrCorrupt)
	}
	require.Equal(t, before, s.writes)
}

func TestVacuumPreview(t *testing.T) {
	ctx := t.Context()
	db, s := vacuumFixture(t)
	rd, err := OpenRemote(ctx, s, WithVersion(1))
	require.NoError(t, err)
	before := s.writes
	p := RetentionPolicy{KeepVersions: 1}
	preview, err := rd.PreviewVacuum(ctx, p)
	require.NoError(t, err)
	require.Equal(t, uint64(2), preview.Head)
	require.Len(t, preview.Versions, 2)
	require.True(t, preview.Versions[0].Current)
	require.True(t, preview.Versions[1].Reclaimable())
	require.Len(t, preview.Files, 4)
	require.True(t, preview.Files[0].Reclaimable())
	require.False(t, preview.Files[2].Reclaimable())
	require.Equal(t, before, s.writes)
	require.NoError(t, rd.Close())
	_, err = rd.PreviewVacuum(ctx, p)
	require.ErrorIs(t, err, ErrClosed)
	_, err = db.PreviewVacuum(ctx, RetentionPolicy{KeepVersions: -1})
	require.ErrorIs(t, err, ErrInvalidArgument)
	keep, err := db.PreviewVacuum(ctx, RetentionPolicy{})
	require.NoError(t, err)
	for _, f := range keep.Files {
		require.False(t, f.Reclaimable())
	}
	aged, err := db.planVacuum(ctx, RetentionPolicy{KeepDuration: time.Hour}, preview.Versions[1].CreatedAt.Add(time.Hour))
	require.NoError(t, err)
	require.True(t, aged.Versions[1].ByAge)
	// Neither the preview nor changes to it can authorize deletion.
	preview.Files[0].Name = "CURRENT"
	require.NoError(t, db.Vacuum(ctx))
	after, err := db.PreviewVacuum(ctx, p)
	require.NoError(t, err)
	require.Len(t, after.Versions, 1)
	require.Equal(t, preview.Files[2:], after.Files)
	require.NoError(t, db.Vacuum(ctx))
}

func TestVacuumPins(t *testing.T) {
	ctx := t.Context()
	db, _ := vacuumFixture(t)
	p := RetentionPolicy{KeepVersions: 1}
	for _, err := range db.Scan(ctx) {
		require.NoError(t, err)
		require.NoError(t, db.Compact([]model.SegmentID{3}, 1))
		plan, err := db.PreviewVacuum(ctx, p)
		require.NoError(t, err)
		var count int
		for _, f := range plan.Files {
			if f.Pins > 0 {
				count++
				require.False(t, f.Reclaimable())
			}
		}
		require.Equal(t, 2, count)
		require.NoError(t, db.Vacuum(ctx))
	}
	plan, err := db.PreviewVacuum(ctx, p)
	require.NoError(t, err)
	require.True(t, plan.Files[0].Reclaimable())
	require.NoError(t, db.Vacuum(ctx))
}

type timeoutStore struct {
	blobstore.BlobStore
	key string
}

func (s timeoutStore) Put(ctx context.Context, key string, b []byte) error {
	if key == s.key {
		return context.DeadlineExceeded
	}
	return s.BlobStore.Put(ctx, key, b)
}
func TestPublicationTimeout(t *testing.T) {
	for _, key := range []string{"CURRENT", "MANIFEST-000001.bin", "segment_1.bin", "segment_1.payload"} {
		t.Run(key, func(t *testing.T) {
			ctx := t.Context()
			db, err := OpenRemote(ctx, timeoutStore{blobstore.NewMemoryStore(), key}, WithMetric(distance.MetricL2), WithDimension(2))
			require.NoError(t, err)
			defer db.Close()
			_, err = db.Insert(ctx, []float32{1, 2}, nil, []byte("x"))
			require.NoError(t, err)
			require.ErrorIs(t, db.Commit(ctx), ErrPublicationUnknown)
			require.ErrorIs(t, db.Commit(ctx), ErrPublicationUnknown)
			_, err = db.PreviewVacuum(ctx, RetentionPolicy{})
			require.ErrorIs(t, err, ErrPublicationUnknown)
		})
	}
}

func TestVacuumSharedFiles(t *testing.T) {
	db, s := vacuumFixture(t)
	ctx := t.Context()
	p := RetentionPolicy{KeepVersions: 2}
	old, err := db.PreviewVacuum(ctx, p)
	require.NoError(t, err)
	require.NoError(t, db.Delete(ctx, 1))
	require.NoError(t, db.Commit(ctx))
	current, err := db.PreviewVacuum(ctx, p)
	require.NoError(t, err)
	require.NotEqual(t, old.Head, current.Head)
	require.Equal(t, 2, current.Files[2].References)
	require.Equal(t, 2, current.Files[3].References)
	require.NoError(t, db.Vacuum(ctx))
	names, err := s.List(ctx, "")
	require.NoError(t, err)
	require.ElementsMatch(t, []string{"CURRENT", "MANIFEST-000003.bin", "segment_3.bin", "segment_3.payload"}, names)
}

func TestGraphSettings(t *testing.T) {
	ctx := t.Context()
	for _, g := range []DiskANNOptions{{Alpha: 0.5}, {PQSubvectors: 3}, {PQCentroids: 257}, {L: -1}, {R: -1}} {
		_, err := OpenRemote(ctx, blobstore.NewMemoryStore(), WithDimension(2), WithMetric(distance.MetricL2), WithCompactionConfig(CompactionConfig{DiskANNOptions: g}))
		require.ErrorIs(t, err, ErrInvalidArgument)
	}
	db, err := OpenRemote(ctx, blobstore.NewMemoryStore(), WithDimension(2), WithMetric(distance.MetricL2), WithMemoryLimit(1))
	require.NoError(t, err)
	defer db.Close()
	_, err = db.Insert(ctx, []float32{1, 2}, nil, nil)
	require.ErrorIs(t, err, ErrBackpressure)
}
