package engine

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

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
	ranges, reads     int
	bytes, pointBytes int64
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
	b.meter.pointBytes += int64(len(p))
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
	require.ErrorIs(t, err, ErrIDExhausted)
	require.NoError(t, db.Commit(ctx))
	require.ErrorIs(t, db.Compact([]model.SegmentID{f.info.ID}, 1), ErrIDExhausted)
}

// A successful source checksum must not let a damaged cache hit become
// the input to a newly checksummed graph.
func TestDiskCompaction(t *testing.T) {
	f := recovery(t, true, true)
	ctx := t.Context()
	raw := f.read(t, f.info.Path)
	h, err := diskann.DecodeHeader(raw)
	require.NoError(t, err)
	db, err := f.open(WithBlockCacheSize(0), WithDiskANNThreshold(1))
	require.NoError(t, err)
	t.Cleanup(func() { _ = db.Close() })
	require.Eventually(t, func() bool {
		_, err := db.Get(ctx, 3, VectorField)
		hits, _ := db.CacheStats()
		return err == nil && hits > 0
	}, 3*time.Second, time.Millisecond)
	loc, ok := db.pkIndex.Get(3)
	require.True(t, ok)
	offset := h.VectorOffset + 4*uint64(h.Dim)*uint64(loc.RowID)
	files, err := filepath.Glob(filepath.Join(db.cacheRoot, "block-*"))
	require.NoError(t, err)
	var edited bool
	for _, path := range files {
		block, err := os.ReadFile(path)
		require.NoError(t, err)
		if bytes.Equal(raw, block) {
			binary.LittleEndian.PutUint32(block[offset:], math.Float32bits(19))
			require.NoError(t, os.WriteFile(path, block, 0600))
			edited = true
		}
	}
	require.True(t, edited)
	require.NoError(t, db.Compact([]model.SegmentID{f.info.ID}, 1))
	require.NoError(t, db.Close())
	rd, err := f.open(WithVerification())
	require.NoError(t, err)
	defer rd.Close()
	rec, err := rd.Get(ctx, 3)
	require.NoError(t, err)
	require.Equal(t, []float32{3, 2}, rec.Vector)
	require.Equal(t, "teal", string(rec.Payload))
}

type stageStore struct {
	blobstore.BlobStore
	damage      string
	cancelAfter string
	cancel      context.CancelFunc
	writes      int
}

func (s *stageStore) Put(ctx context.Context, key string, data []byte) error {
	s.writes++
	if s.damage != "" && strings.HasSuffix(key, s.damage) {
		data = bytes.Clone(data)
		data[len(data)-1] ^= 1
	}
	err := s.BlobStore.Put(ctx, key, data)
	if err == nil && s.cancel != nil && (strings.HasSuffix(key, s.cancelAfter) || strings.HasPrefix(key, s.cancelAfter)) {
		s.cancel()
	}
	return err
}

func TestStageVerification(t *testing.T) {
	for _, suffix := range []string{".bin", ".payload"} {
		t.Run(suffix, func(t *testing.T) {
			f := recovery(t, true, false)
			ctx := t.Context()
			head := f.read(t, "CURRENT")
			store := &stageStore{BlobStore: f.store, damage: suffix}
			db, err := OpenRemote(ctx, store, WithVerification(), WithDiskANNThreshold(1))
			require.NoError(t, err)
			defer db.Close()
			id, err := db.Insert(ctx, []float32{6, 2}, nil, []byte("cyan"))
			require.NoError(t, err)
			write := func() error {
				if suffix == ".bin" {
					return db.Compact([]model.SegmentID{f.info.ID}, 1)
				}
				return db.Commit(ctx)
			}
			require.ErrorIs(t, write(), ErrCorrupt)
			require.Equal(t, head, f.read(t, "CURRENT"))
			require.Equal(t, f.version, db.Stats().ManifestID)
			rec, err := db.Get(ctx, id)
			require.NoError(t, err)
			require.Equal(t, "cyan", string(rec.Payload))
			store.damage = ""
			require.NoError(t, write())
			require.NoError(t, db.Commit(ctx))
			require.NoError(t, db.Close())
			rd, err := f.open(WithVerification())
			require.NoError(t, err)
			defer rd.Close()
			for k, want := range map[model.ID]string{3: "teal", id: "cyan"} {
				rec, err := rd.Get(ctx, k)
				require.NoError(t, err)
				require.Equal(t, want, string(rec.Payload))
			}
		})
	}
}

func TestStageCancellation(t *testing.T) {
	for index, key := range []string{".bin", ".payload", "MANIFEST-", "CURRENT"} {
		t.Run(key, func(t *testing.T) {
			f := recovery(t, true, false)
			head := f.read(t, "CURRENT")
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			store := &stageStore{BlobStore: f.store, cancelAfter: key, cancel: cancel}
			db, err := OpenRemote(ctx, store, WithVerification())
			require.NoError(t, err)
			defer db.Close()
			id, err := db.Insert(ctx, []float32{6, 2}, nil, []byte("cyan"))
			require.NoError(t, err)
			err = db.Commit(ctx)
			require.Equal(t, index+1, store.writes)
			if key == "CURRENT" {
				require.NoError(t, err)
			} else {
				require.ErrorIs(t, err, context.Canceled)
				require.NotErrorIs(t, err, ErrPublicationUnknown)
				require.Equal(t, head, f.read(t, "CURRENT"))
				store.cancel = nil
				require.NoError(t, db.Commit(t.Context()))
			}
			require.NoError(t, db.Close())
			rd, err := f.open(WithVerification())
			require.NoError(t, err)
			defer rd.Close()
			rec, err := rd.Get(t.Context(), id)
			require.NoError(t, err)
			require.Equal(t, "cyan", string(rec.Payload))
		})
	}
}

type shortKeys struct{ segment.Segment }

func (shortKeys) RowCount() uint32 { return 4097 }
func (shortKeys) FetchIDs(_ context.Context, rows []uint32, dst []model.ID) error {
	for i, row := range rows {
		if row < 4096 {
			dst[i] = model.ID(row + 1)
		}
	}
	return nil
}

type badRow struct {
	segment.Segment
	row uint32
	vec []float32
}

func (s badRow) Iterate(_ context.Context, yield func(uint32, model.ID, []float32, metadata.Document, []byte) error) error {
	return yield(s.row, 1, s.vec, nil, nil)
}

func TestStageSelection(t *testing.T) {
	ctx := t.Context()
	seen := 0
	err := walkIDs(ctx, shortKeys{}, manifest.SegmentInfo{MinID: 1, MaxID: 4096}, func(uint32, model.ID) error { seen++; return nil })
	require.ErrorIs(t, err, ErrCorrupt)
	require.Equal(t, 4096, seen)
	e, store := retainedFixture(t)
	before, err := store.List(ctx, "")
	require.NoError(t, err)
	base := e.current.Load().segments[3].Segment
	for _, s := range []badRow{{base, 1, []float32{1}}, {base, 0, []float32{float32(math.NaN())}}, {base, 0, []float32{math.MaxFloat32}}, {base, 0, nil}} {
		out, err := e.buildSegment(ctx, 12, 1, []segment.Segment{s}, map[model.SegmentID][]uint32{})
		require.ErrorIs(t, err, ErrCorrupt)
		require.Nil(t, out)
	}
	after, err := store.List(ctx, "")
	require.NoError(t, err)
	require.ElementsMatch(t, before, after)
}

func TestStageReadCost(t *testing.T) {
	for _, verify := range []bool{false, true} {
		meter := &recoveryMeter{BlobStore: blobstore.NewMemoryStore()}
		opts := []Option{WithDimension(2), WithMetric(distance.MetricL2), WithDiskCacheSize(0), WithBlockCacheSize(0)}
		if verify {
			opts = append(opts, WithVerification())
		}
		db, err := OpenRemote(t.Context(), meter, opts...)
		require.NoError(t, err)
		defer db.Close()
		const size = 128 << 10
		_, err = db.Insert(t.Context(), []float32{1, 2}, nil, make([]byte, size))
		require.NoError(t, err)
		require.NoError(t, db.Commit(t.Context()))
		want := db.SegmentInfo()[0].Size
		if !verify {
			want -= size
		}
		require.Equal(t, want, meter.bytes)
		require.Equal(t, 2, meter.ranges)
		require.Zero(t, meter.reads)
		t.Logf("verify=%t ranges=%d bytes=%d", verify, meter.ranges, meter.bytes)
		require.NoError(t, db.Close())
	}
}

type stageReadStore struct {
	blobstore.BlobStore
	fail error
	open int
}
type stageReadBlob struct {
	blobstore.Blob
	store *stageReadStore
}

func (s *stageReadStore) Open(ctx context.Context, key string) (blobstore.Blob, error) {
	b, err := s.BlobStore.Open(ctx, key)
	if err == nil && strings.HasPrefix(key, "segment_") && s.fail != nil {
		s.open++
		return stageReadBlob{b, s}, nil
	}
	return b, err
}
func (b stageReadBlob) ReadRange(context.Context, int64, int64) (io.ReadCloser, error) {
	return nil, b.store.fail
}
func (b stageReadBlob) Close() error {
	b.store.open--
	return b.Blob.Close()
}

func TestStageReadFailure(t *testing.T) {
	f := recovery(t, true, false)
	ctx := t.Context()
	head := f.read(t, "CURRENT")
	store := &stageReadStore{BlobStore: f.store}
	db, err := OpenRemote(ctx, store, WithVerification())
	require.NoError(t, err)
	defer db.Close()
	id, err := db.Insert(ctx, []float32{6, 2}, nil, []byte("cyan"))
	require.NoError(t, err)
	for _, failure := range []error{context.Canceled, io.ErrClosedPipe} {
		store.fail = failure
		err = db.Commit(ctx)
		require.ErrorIs(t, err, failure)
		require.NotErrorIs(t, err, ErrPublicationUnknown)
		require.Zero(t, store.open)
		require.Equal(t, head, f.read(t, "CURRENT"))
	}
	store.fail = nil
	require.NoError(t, db.Commit(ctx))
	require.NoError(t, db.Close())
	rd, err := f.open(WithVerification())
	require.NoError(t, err)
	defer rd.Close()
	rec, err := rd.Get(ctx, id)
	require.NoError(t, err)
	require.Equal(t, "cyan", string(rec.Payload))
}
