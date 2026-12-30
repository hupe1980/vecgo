package engine

import (
	"context"
	"errors"
	"io"
	"slices"
	"testing"
	"time"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/hash"
	"github.com/hupe1980/vecgo/internal/manifest"
	"github.com/hupe1980/vecgo/internal/segment/flat"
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
	if prefix == "MANIFEST-" && (s.fault == "omit" || s.fault == "ambiguous") {
		names = slices.DeleteFunc(names, func(key string) bool { return key == "MANIFEST-000001.bin" })
	}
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

func TestInventoryConflict(t *testing.T) {
	ctx := t.Context()
	for _, change := range []string{"payload", "keys", "delete", "current"} {
		t.Run(change, func(t *testing.T) {
			e, s := retainedFixture(t)
			id := uint64(2)
			if change == "current" {
				id = 4
			}
			m, err := manifest.NewStore(s).LoadVersion(ctx, id)
			require.NoError(t, err)
			seg := &m.Segments[0]
			switch change {
			case "payload":
				b, err := s.Open(ctx, seg.Path)
				require.NoError(t, err)
				seg.HasPayload, seg.Size, seg.DirectoryCRC = false, b.Size(), 0
				require.NoError(t, b.Close())
			case "keys":
				seg.HeaderCRC++
			case "current":
				m.MaxID++
			case "delete":
				old, err := manifest.NewStore(s).LoadVersion(ctx, 1)
				require.NoError(t, err)
				old.Segments[0].Deleted = []uint32{1}
				replaceManifest(t, s, old)
			}
			replaceManifest(t, s, m)
			before, err := s.List(ctx, "")
			require.NoError(t, err)
			preview, err := e.PreviewVacuum(ctx, RetentionPolicy{KeepVersions: 1})
			require.ErrorIs(t, err, ErrCorrupt)
			require.Empty(t, preview.Files)
			require.ErrorIs(t, e.Vacuum(ctx), ErrCorrupt)
			after, err := s.List(ctx, "")
			require.NoError(t, err)
			require.ElementsMatch(t, before, after)
		})
	}
}

type combinedDelete struct {
	blobstore.BlobStore
	failure error
}

func (s *combinedDelete) Delete(ctx context.Context, key string) error {
	if key == "segment_1.bin" && s.failure != nil {
		return errors.Join(blobstore.ErrNotFound, s.failure)
	}
	return s.BlobStore.Delete(ctx, key)
}

func TestVacuumDeleteFailure(t *testing.T) {
	ctx := t.Context()
	e, s := retainedFixture(t)
	require.NoError(t, e.Close())
	d := &combinedDelete{s, errors.New("delete response lost")}
	db, err := OpenRemote(ctx, d, WithRetentionPolicy(RetentionPolicy{KeepVersions: 1}))
	require.NoError(t, err)
	defer db.Close()
	require.ErrorIs(t, db.Vacuum(ctx), d.failure)
	d.failure = nil
	require.NoError(t, db.Vacuum(ctx))
	names, err := s.List(ctx, "segment_")
	require.NoError(t, err)
	require.NotContains(t, names, "segment_1.bin")
}

func TestVacuumSharedPayloadConflict(t *testing.T) {
	ctx := t.Context()
	s := blobstore.NewMemoryStore()
	db, err := OpenRemote(ctx, s, WithDimension(1), WithMetric(distance.MetricL2))
	require.NoError(t, err)
	ids, err := db.BatchInsert(ctx, [][]float32{{1}, {2}}, nil, [][]byte{[]byte("one"), []byte("two")})
	require.NoError(t, err)
	require.NoError(t, db.Commit(ctx))
	require.NoError(t, db.Delete(ctx, ids[0]))
	require.NoError(t, db.Commit(ctx))
	require.NoError(t, db.Close())
	// Each manifest alone passes its checksum. Only the pair reveals the conflict.
	m, err := manifest.NewStore(s).Load(ctx)
	require.NoError(t, err)
	seg := &m.Segments[0]
	b, err := s.Open(ctx, seg.Path)
	require.NoError(t, err)
	seg.HasPayload, seg.Size, seg.DirectoryCRC = false, b.Size(), 0
	require.NoError(t, b.Close())
	replaceManifest(t, s, m)
	_, err = OpenRemote(ctx, s, WithVerification())
	require.ErrorIs(t, err, ErrCorrupt)
	// Simulate older files whose headers did not record payload presence.
	data := make([]byte, seg.Size)
	b, err = s.Open(ctx, seg.Path)
	require.NoError(t, err)
	_, err = b.ReadAt(ctx, data, 0)
	require.NoError(t, err)
	require.NoError(t, b.Close())
	header, err := flat.DecodeHeader(data)
	require.NoError(t, err)
	header.PayloadMode = 0
	copy(data, header.Encode())
	require.NoError(t, s.Put(ctx, seg.Path, data))
	seg.HeaderCRC = hash.CRC32C(data[:flat.HeaderSize])
	replaceManifest(t, s, m)
	old, err := manifest.NewStore(s).LoadVersion(ctx, 1)
	require.NoError(t, err)
	old.Segments[0].HeaderCRC = seg.HeaderCRC
	replaceManifest(t, s, old)
	db, err = OpenRemote(ctx, s, WithRetentionPolicy(RetentionPolicy{KeepVersions: 1}))
	require.NoError(t, err)
	defer db.Close()
	require.ErrorIs(t, db.Vacuum(ctx), ErrCorrupt)
	names, err := s.List(ctx, "")
	require.NoError(t, err)
	require.Contains(t, names, "segment_1.payload")
	require.Contains(t, names, "MANIFEST-000001.bin")
}

func TestInventoryGap(t *testing.T) {
	for _, fault := range []string{"omit", "ambiguous"} {
		t.Run(fault, func(t *testing.T) {
			db, s := vacuumFixture(t)
			ctx := t.Context()
			s.fault = fault
			want := ErrCorrupt
			if fault == "ambiguous" {
				want = io.ErrClosedPipe
			}
			before := s.writes
			preview, err := db.PreviewVacuum(ctx, RetentionPolicy{KeepVersions: 2})
			require.ErrorIs(t, err, want)
			require.Empty(t, preview.Versions)
			require.Empty(t, preview.Files)
			require.ErrorIs(t, db.Vacuum(ctx), want)
			require.Equal(t, before, s.writes)
			s.fault = ""
			reader, err := OpenRemote(ctx, s, WithVersion(1), WithVerification())
			require.NoError(t, err)
			rec, err := reader.Get(ctx, 1)
			require.NoError(t, err)
			require.Equal(t, "original", string(rec.Payload))
			require.NoError(t, reader.Close())
			require.NoError(t, db.Vacuum(ctx))
			require.NoError(t, db.Vacuum(ctx))
			reader, err = OpenRemote(ctx, s, ReadOnly(), WithVerification())
			require.NoError(t, err)
			defer reader.Close()
			rec, err = reader.Get(ctx, 1)
			require.NoError(t, err)
			require.Equal(t, "original", string(rec.Payload))
		})
	}
}

func (s *inventoryStore) Open(ctx context.Context, key string) (blobstore.Blob, error) {
	if key == "MANIFEST-000001.bin" && s.fault == "ambiguous" {
		return nil, errors.Join(blobstore.ErrNotFound, io.ErrClosedPipe)
	}
	return s.faultStore.Open(ctx, key)
}
