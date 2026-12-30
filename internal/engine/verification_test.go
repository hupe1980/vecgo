package engine

import (
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"strings"
	"testing"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/manifest"
	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/internal/segment/diskann"
	"github.com/hupe1980/vecgo/internal/segment/flat"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

type recoveryFixture struct {
	store   blobstore.BlobStore
	open    func(...Option) (*Engine, error)
	info    manifest.SegmentInfo
	version uint64
}

func recovery(t *testing.T, remote, graph bool) recoveryFixture {
	t.Helper()
	ctx := t.Context()
	var f recoveryFixture
	if remote {
		f.store = blobstore.NewMemoryStore()
		f.open = func(opts ...Option) (*Engine, error) { return OpenRemote(ctx, f.store, opts...) }
	} else {
		dir := t.TempDir()
		f.store = blobstore.NewLocalStore(dir)
		f.open = func(opts ...Option) (*Engine, error) { return OpenLocal(ctx, dir, opts...) }
	}
	db, err := f.open(WithDimension(2), WithMetric(distance.MetricL2), WithDiskANNThreshold(1))
	require.NoError(t, err)
	for i := 1; i <= 5; i++ {
		var body []byte
		if i == 3 {
			body = []byte("teal")
		}
		_, err = db.Insert(ctx, []float32{float32(i), 2}, metadata.Document{"value": metadata.Int(int64(i))}, body)
		require.NoError(t, err)
	}
	require.NoError(t, db.Delete(ctx, 2))
	require.NoError(t, db.Commit(ctx))
	if graph {
		require.NoError(t, db.Compact([]model.SegmentID{1}, 1))
	}
	f.info = db.SegmentInfo()[0]
	f.version = db.Stats().ManifestID
	require.Equal(t, graph, f.info.Graph)
	require.NoError(t, db.Close())
	return f
}

func (f recoveryFixture) payload() string { return fmt.Sprintf("segment_%d.payload", f.info.ID) }
func (f recoveryFixture) read(t *testing.T, path string) []byte {
	t.Helper()
	b, err := f.store.Open(t.Context(), path)
	require.NoError(t, err)
	data := make([]byte, b.Size())
	_, err = b.ReadAt(t.Context(), data, 0)
	require.NoError(t, err)
	require.NoError(t, b.Close())
	return data
}
func (f recoveryFixture) damage(t *testing.T, path string, offset int) func() {
	t.Helper()
	data := f.read(t, path)
	if offset < 0 {
		offset += len(data)
	}
	data[offset] ^= 1
	require.NoError(t, f.store.Put(t.Context(), path, data))
	return func() {
		data[offset] ^= 1
		require.NoError(t, f.store.Put(t.Context(), path, data))
	}
}
func (f recoveryFixture) rejected(t *testing.T, opts ...Option) {
	t.Helper()
	db, err := f.open(opts...)
	if db != nil {
		db.Close()
	}
	require.Nil(t, db)
	require.ErrorIs(t, err, ErrCorrupt)
}

func TestVerifyVersion(t *testing.T) {
	for _, remote := range []bool{false, true} {
		f := recovery(t, remote, true)
		f.damage(t, f.payload(), -1)
		f.rejected(t, WithVerification())
		old, err := f.open(WithVersion(1), WithVerification())
		require.NoError(t, err)
		rec, err := old.Get(t.Context(), 3)
		require.NoError(t, err)
		require.Equal(t, "teal", string(rec.Payload))
		require.NoError(t, old.Close())
	}
}

func TestVerifyDamage(t *testing.T) {
	for _, remote := range []bool{false, true} {
		for _, graph := range []bool{false, true} {
			t.Run(fmt.Sprintf("remote=%t/graph=%t", remote, graph), func(t *testing.T) {
				f := recovery(t, remote, graph)
				ctx := t.Context()
				current := f.read(t, "CURRENT")
				// The full check includes bodies for rows deleted in the selected version.
				db, err := f.open()
				require.NoError(t, err)
				require.NoError(t, db.Delete(ctx, 3))
				require.NoError(t, db.Commit(ctx))
				require.NoError(t, db.Close())
				require.NotEqual(t, current, f.read(t, "CURRENT"))
				current = f.read(t, "CURRENT")
				vector := flat.HeaderSize
				if graph {
					vector = diskann.HeaderSize
				}
				for _, tc := range []struct {
					path       string
					offset     int
					lazyReject bool
				}{
					{f.info.Path, 6, true}, {f.info.Path, vector + 3, !graph}, {f.info.Path, -1, !graph}, {f.payload(), 0, true}, {f.payload(), -1, false},
				} {
					restore := f.damage(t, tc.path, tc.offset)
					f.rejected(t, WithVerification())
					if tc.lazyReject {
						f.rejected(t)
					}
					require.Equal(t, current, f.read(t, "CURRENT"))
					restore()
				}
				for _, name := range []string{f.info.Path, f.payload()} {
					data := f.read(t, name)
					require.NoError(t, f.store.Put(ctx, name, data[:len(data)-1]))
					f.rejected(t)
					require.NoError(t, f.store.Put(ctx, name, data))
				}
				db, err = f.open(WithVerification())
				require.NoError(t, err)
				require.NoError(t, db.Close())
			})
		}
	}
}

func TestGraphKeys(t *testing.T) {
	for _, remote := range []bool{false, true} {
		f := recovery(t, remote, true)
		data := f.read(t, f.info.Path)
		h, err := diskann.DecodeHeader(data)
		require.NoError(t, err)
		// 2 was deleted before compaction. Substitution preserves uniqueness and bounds.
		found := false
		for i := range h.RowCount {
			at := data[h.PKOffset+8*uint64(i):]
			if binary.LittleEndian.Uint64(at) == 3 {
				binary.LittleEndian.PutUint64(at, 2)
				found = true
				break
			}
		}
		require.True(t, found)
		require.NoError(t, f.store.Put(t.Context(), f.info.Path, data))
		f.rejected(t)
	}
}

func TestPayloadChecksum(t *testing.T) {
	for _, graph := range []bool{false, true} {
		f := recovery(t, true, graph)
		f.damage(t, f.payload(), -1)
		ctx := t.Context()
		db, err := f.open()
		require.NoError(t, err)
		defer db.Close()
		ids := []model.ID{3, 3}
		rows, err := db.GetMany(ctx, ids, MetadataField)
		require.NoError(t, err)
		require.Len(t, rows, 2)
		require.Nil(t, rows[0].Payload)
		rec, err := db.Get(ctx, 3)
		require.ErrorIs(t, err, ErrCorrupt)
		require.Nil(t, rec)
		rows, err = db.GetMany(ctx, ids, PayloadField)
		require.ErrorIs(t, err, ErrCorrupt)
		require.Empty(t, rows)
		var scanErr error
		for row, err := range db.Scan(ctx, WithScanFields(PayloadField)) {
			if err != nil {
				scanErr = err
				require.Nil(t, row)
				break
			}
			require.Empty(t, row.Payload)
		}
		require.ErrorIs(t, scanErr, ErrCorrupt)
		hits, err := db.Search(ctx, []float32{3, 2}, 4, WithPayload())
		require.ErrorIs(t, err, ErrCorrupt)
		require.Empty(t, hits)
		require.ErrorIs(t, db.Compact([]model.SegmentID{f.info.ID}, 1), ErrCorrupt)
		require.Equal(t, f.version, db.Stats().ManifestID)
	}
}

func TestVerifiedCompaction(t *testing.T) {
	for _, remote := range []bool{false, true} {
		f := recovery(t, remote, true)
		restore := f.damage(t, f.info.Path, diskann.HeaderSize+3)
		current := f.read(t, "CURRENT")
		db, err := f.open()
		require.NoError(t, err)
		ids := []model.SegmentID{f.info.ID}
		require.ErrorIs(t, db.Compact(ids, 1), ErrCorrupt)
		require.Equal(t, f.version, db.Stats().ManifestID)
		require.NoError(t, db.Close())
		require.Equal(t, current, f.read(t, "CURRENT"))
		restore()
		db, err = f.open(WithVerification())
		require.NoError(t, err)
		require.NoError(t, db.Compact(ids, 1))
		require.Greater(t, db.Stats().ManifestID, f.version)
		require.NoError(t, db.Close())
	}
}

type recoveryMeter struct {
	blobstore.BlobStore
	ranges, reads int
	bytes         int64
}
type measuredBlob struct {
	blobstore.Blob
	meter *recoveryMeter
}

func (s *recoveryMeter) Open(ctx context.Context, key string) (blobstore.Blob, error) {
	b, err := s.BlobStore.Open(ctx, key)
	if err == nil && strings.HasPrefix(key, "segment_") {
		return measuredBlob{b, s}, nil
	}
	return b, err
}
func (b measuredBlob) ReadAt(ctx context.Context, p []byte, off int64) (int, error) {
	b.meter.reads++
	return b.Blob.ReadAt(ctx, p, off)
}
func (b measuredBlob) ReadRange(ctx context.Context, off, n int64) (io.ReadCloser, error) {
	b.meter.ranges++
	b.meter.bytes += n
	return b.Blob.ReadRange(ctx, off, n)
}

func TestColdFlat(t *testing.T) {
	ctx := t.Context()
	base := blobstore.NewMemoryStore()
	w, err := OpenRemote(ctx, base, WithDimension(2), WithMetric(distance.MetricL2))
	require.NoError(t, err)
	vectors := make([][]float32, 16384)
	for i := range vectors {
		vectors[i] = []float32{1, 2}
	}
	_, err = w.BatchInsertDeferred(ctx, vectors, nil, nil)
	require.NoError(t, err)
	require.NoError(t, w.Commit(ctx))
	info := w.SegmentInfo()[0]
	require.False(t, info.HasPayload)
	require.NoError(t, w.Close())
	names, err := base.List(ctx, "segment_")
	require.NoError(t, err)
	require.Equal(t, []string{info.Path}, names)
	meter := &recoveryMeter{BlobStore: base}
	db, err := OpenRemote(ctx, meter, ReadOnly(), WithVerification())
	require.NoError(t, err)
	require.NoError(t, db.Close())
	require.Equal(t, 1, meter.ranges)
	require.Zero(t, meter.reads)
	require.Equal(t, info.Size, meter.bytes)

	f := recovery(t, true, false)
	meter = &recoveryMeter{BlobStore: f.store}
	db, err = OpenRemote(ctx, meter, ReadOnly())
	require.NoError(t, err)
	defer db.Close()
	for rec, err := range db.Scan(ctx, WithScanFields(MetadataField)) {
		require.NoError(t, err)
		require.NotEmpty(t, rec.Metadata)
	}
	require.Zero(t, meter.reads)
	require.Equal(t, 2, meter.ranges)
	require.Equal(t, int64(len(f.read(t, f.info.Path)))+int64(f.info.RowCount)*segment.PayloadEntrySize, meter.bytes)
}

func TestVerifyHead(t *testing.T) {
	f := recovery(t, true, true)
	ctx := t.Context()
	db, err := f.open(WithRetentionPolicy(RetentionPolicy{KeepVersions: 1}))
	require.NoError(t, err)
	defer db.Close()
	before, err := f.store.List(ctx, "")
	require.NoError(t, err)
	head := f.read(t, "CURRENT")
	require.EqualValues(t, 2, binary.LittleEndian.Uint64(head[4:]))
	head[4] = 1
	require.NoError(t, f.store.Put(ctx, "CURRENT", head))
	f.rejected(t, WithVerification())
	f.rejected(t, ReadOnly())
	require.ErrorIs(t, db.Vacuum(ctx), ErrCorrupt)
	after, err := f.store.List(ctx, "")
	require.NoError(t, err)
	require.ElementsMatch(t, before, after)
	require.NoError(t, f.store.Put(ctx, "CURRENT", []byte("MANIFEST-000001.bin")))
	_, err = f.open(WithVerification())
	require.ErrorIs(t, err, ErrIncompatibleFormat)
}

func TestVerifyCounters(t *testing.T) {
	ctx := t.Context()
	f := recovery(t, true, false)
	db, err := f.open()
	require.NoError(t, err)
	defer db.Close()
	db.lsn.Store(math.MaxUint64 - 2)
	// A final sequence number remains available to publish a partial batch.
	n, err := db.BatchDelete(ctx, []model.ID{1, 3})
	require.ErrorIs(t, err, ErrIDExhausted)
	require.Equal(t, 1, n)
	_, err = db.Insert(ctx, []float32{2, 3}, nil, nil)
	require.ErrorIs(t, err, ErrIDExhausted)
	require.NoError(t, db.Commit(ctx))
	require.EqualValues(t, uint64(math.MaxUint64), db.lsn.Load())
	_, err = db.Get(ctx, 3)
	require.NoError(t, err)
	require.ErrorIs(t, db.Compact([]model.SegmentID{f.info.ID}, 1), ErrIDExhausted)
	db.lsn.Store(10)
	db.manifest.NextSegmentID = math.MaxUint64
	_, err = db.Insert(ctx, []float32{2, 3}, nil, nil)
	require.NoError(t, err)
	require.ErrorIs(t, db.Commit(ctx), ErrIDExhausted)
	require.ErrorIs(t, db.Compact([]model.SegmentID{f.info.ID}, 1), ErrIDExhausted)
}
