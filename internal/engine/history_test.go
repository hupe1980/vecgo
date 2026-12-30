package engine

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/manifest"
	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

type historyStore struct {
	blobstore.BlobStore
	manifests, lists, data int
	failKey                string
	failure                error
}

func (s *historyStore) Open(ctx context.Context, key string) (blobstore.Blob, error) {
	if strings.HasPrefix(key, "MANIFEST-") {
		s.manifests++
	}
	if strings.HasPrefix(key, "segment_") {
		s.data++
	}
	if key == s.failKey {
		return nil, s.failure
	}
	return s.BlobStore.Open(ctx, key)
}

func (s *historyStore) List(ctx context.Context, prefix string) ([]string, error) {
	s.lists++
	return s.BlobStore.List(ctx, prefix)
}

func (s *historyStore) reset() { s.manifests, s.lists, s.data = 0, 0, 0 }

func replaceManifest(t *testing.T, s blobstore.BlobStore, m *manifest.Manifest) {
	t.Helper()
	var buf bytes.Buffer
	require.NoError(t, m.WriteBinary(&buf))
	require.NoError(t, s.Put(t.Context(), fmt.Sprintf("MANIFEST-%06d.bin", m.ID), buf.Bytes()))
}

func retainedFixture(t *testing.T) (*Engine, *historyStore) {
	t.Helper()
	ctx := t.Context()
	s := &historyStore{BlobStore: blobstore.NewMemoryStore()}
	e, err := OpenRemote(ctx, s, WithDimension(1), WithMetric(distance.MetricL2), WithCompactionThreshold(100), WithRetentionPolicy(RetentionPolicy{KeepVersions: 1}))
	require.NoError(t, err)
	t.Cleanup(func() { _ = e.Close() })
	ids, err := e.BatchInsert(ctx, [][]float32{{1}, {2}}, nil, [][]byte{[]byte("one"), []byte("two")})
	require.NoError(t, err)
	require.NoError(t, e.Commit(ctx))
	require.NoError(t, e.Delete(ctx, ids[0]))
	require.NoError(t, e.Commit(ctx))
	require.NoError(t, e.Compact([]model.SegmentID{1}, 1))
	// A newly flushed segment can have a lower ID than the compacted one.
	_, err = e.Insert(ctx, []float32{3}, nil, nil)
	require.NoError(t, err)
	require.NoError(t, e.Commit(ctx))
	s.reset()
	return e, s
}

func TestTimestampCost(t *testing.T) {
	ctx := t.Context()
	_, s := retainedFixture(t)
	// Explicit wall times also cover ties and a clock moving backwards.
	stamp := time.Date(2026, 1, 1, 1, 2, 3, 0, time.UTC)
	for i, offset := range []int{1, 4, 1, 5} {
		m, err := manifest.NewStore(s).LoadVersion(ctx, uint64(i+1))
		require.NoError(t, err)
		m.CreatedAt = stamp.Add(time.Duration(offset) * time.Second)
		replaceManifest(t, s, m)
		if i == 3 {
			m.ID++
			m.CreatedAt = stamp
			replaceManifest(t, s, m)
		}
	}
	for _, tc := range []struct {
		offset       int
		want         uint64
		reads, lists int
	}{{5, 4, 1, 0}, {1, 3, 2, 1}, {4, 3, 2, 1}, {0, 0, 4, 1}} {
		s.reset()
		reader, err := OpenRemote(ctx, s, WithTimestamp(stamp.Add(time.Duration(tc.offset)*time.Second)))
		if tc.want == 0 {
			require.ErrorIs(t, err, ErrNotFound)
		} else {
			require.NoError(t, err)
			require.Equal(t, tc.want, reader.Stats().ManifestID)
			require.NoError(t, reader.Close())
		}
		require.Equal(t, tc.reads, s.manifests)
		require.Equal(t, tc.lists, s.lists)
	}
	s.failKey, s.failure = "MANIFEST-000002.bin", errors.New("old publication unreadable")
	reader, err := OpenRemote(ctx, s, WithTimestamp(stamp.Add(time.Second)))
	require.NoError(t, err)
	require.NoError(t, reader.Close())
	_, err = OpenRemote(ctx, s, WithTimestamp(stamp))
	require.ErrorIs(t, err, s.failure)
}

type publicationTimeout bool

func (e publicationTimeout) Timeout() bool { return bool(e) }

func (e publicationTimeout) Error() string { return fmt.Sprintf("timeout %t", e.Timeout()) }

type stalledPut struct{ blobstore.BlobStore }

func (s stalledPut) Put(ctx context.Context, name string, data []byte) error {
	if name == "CURRENT" {
		return fmt.Errorf("commit: %w", errors.Join(publicationTimeout(false), publicationTimeout(true)))
	}
	return s.BlobStore.Put(ctx, name, data)
}

func TestJoinedPublication(t *testing.T) {
	ctx := t.Context()
	e, err := OpenRemote(ctx, stalledPut{blobstore.NewMemoryStore()}, WithDimension(1), WithMetric(distance.MetricL2))
	require.NoError(t, err)
	defer e.Close()
	_, err = e.Insert(ctx, []float32{1}, nil, nil)
	require.NoError(t, err)
	v, err := e.CommitVersion(ctx)
	require.Zero(t, v)
	require.ErrorIs(t, err, publicationTimeout(true))
	require.ErrorIs(t, err, publicationTimeout(false))
	require.ErrorIs(t, err, ErrPublicationUnknown)
	_, err = e.Insert(ctx, []float32{1}, nil, nil)
	require.ErrorIs(t, err, ErrPublicationUnknown)
	_, err = e.ListVersions(ctx, 1)
	require.ErrorIs(t, err, ErrPublicationUnknown)
}

type incompleteRows struct {
	segment.Segment
	extra bool
}

func (s incompleteRows) Iterate(_ context.Context, yield func(uint32, model.ID, []float32, metadata.Document, []byte) error) error {
	if s.extra {
		for i := range 2 {
			if err := yield(uint32(i), model.ID(i+1), []float32{1}, nil, nil); err != nil {
				return err
			}
		}
	}
	return nil
}

func TestBuildCount(t *testing.T) {
	e, s := retainedFixture(t)
	ctx := t.Context()
	before, err := s.List(ctx, "")
	require.NoError(t, err)
	snap := e.current.Load()
	for _, extra := range []bool{false, true} {
		input := incompleteRows{snap.segments[3].Segment, extra}
		staged, err := e.buildSegment(ctx, 12, 1, []segment.Segment{input}, map[model.SegmentID][]uint32{3: nil})
		require.ErrorIs(t, err, ErrCorrupt)
		require.Nil(t, staged)
	}
	after, err := s.List(ctx, "")
	require.NoError(t, err)
	require.ElementsMatch(t, before, after)
}

func TestHistory(t *testing.T) {
	ctx := t.Context()
	e, s := retainedFixture(t)
	_, err := e.Insert(ctx, []float32{4}, nil, nil)
	require.NoError(t, err)
	versions, err := e.ListVersions(ctx, 0)
	require.NoError(t, err)
	require.Len(t, versions, 4)
	for i, v := range versions {
		require.Equal(t, uint64(4-i), v.ID)
		require.Equal(t, []int{2, 1, 1, 2}[i], v.RowCount)
		require.Equal(t, []int{2, 1, 1, 1}[i], v.SegmentCount)
		r, err := OpenRemote(ctx, s, WithVersion(v.ID))
		require.NoError(t, err)
		stats := r.Stats()
		require.Equal(t, stats.RowCount, v.RowCount)
		require.Equal(t, stats.SegmentCount, v.SegmentCount)
		require.True(t, v.CreatedAt.Equal(r.manifest.CreatedAt))
		current, err := r.ListVersions(ctx, 1)
		require.NoError(t, err)
		require.Equal(t, versions[:1], current)
		require.NoError(t, r.Close())
	}
	versions[0] = VersionInfo{}
	require.NoError(t, e.Vacuum(ctx))
	after, err := e.ListVersions(ctx, 0)
	require.NoError(t, err)
	require.Len(t, after, 1)
	require.Equal(t, uint64(4), after[0].ID)
	require.Equal(t, 2, after[0].RowCount)
}

func TestHistoryLimit(t *testing.T) {
	ctx := t.Context()
	empty, err := OpenRemote(ctx, blobstore.NewMemoryStore(), WithDimension(1), WithMetric(distance.MetricL2))
	require.NoError(t, err)
	items, err := empty.ListVersions(ctx, 1)
	require.NoError(t, err)
	require.Empty(t, items)
	require.NoError(t, empty.Close())
	_, err = empty.ListVersions(ctx, 0)
	require.ErrorIs(t, err, ErrClosed)

	e, s := retainedFixture(t)
	_, err = e.ListVersions(ctx, -1)
	require.ErrorIs(t, err, ErrInvalidArgument)
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	_, err = e.ListVersions(canceled, 1)
	require.ErrorIs(t, err, context.Canceled)
	for _, tc := range []struct{ limit, want, lists int }{{1, 1, 0}, {3, 3, 1}, {0, 4, 1}, {math.MaxInt, 4, 1}} {
		s.reset()
		got, err := e.ListVersions(ctx, tc.limit)
		require.NoError(t, err)
		require.Len(t, got, tc.want)
		require.Equal(t, tc.want, s.manifests)
		require.Equal(t, tc.lists, s.lists)
		require.Zero(t, s.data)
	}
	failure := errors.New("manifest transport interrupted")
	s.failKey = "MANIFEST-000002.bin"
	for _, problem := range []error{failure, errors.Join(blobstore.ErrNotFound, failure), blobstore.ErrNotFound} {
		s.failure = problem
		items, err = e.ListVersions(ctx, 3)
		require.Nil(t, items)
		if errors.Is(problem, failure) {
			require.ErrorIs(t, err, failure)
		} else {
			require.ErrorIs(t, err, ErrCorrupt)
			_, err = OpenRemote(ctx, s, WithVersion(2))
			require.ErrorIs(t, err, ErrNotFound)
		}
	}
	s.failKey = "MANIFEST-000004.bin"
	_, err = OpenRemote(ctx, s, WithTimestamp(time.Now()))
	require.ErrorIs(t, err, ErrCorrupt)
}

func TestGraphPayloadMismatch(t *testing.T) {
	ctx := t.Context()
	s := blobstore.NewMemoryStore()
	e, err := OpenRemote(ctx, s, WithDimension(1), WithMetric(distance.MetricL2), WithCompactionConfig(CompactionConfig{DiskANNThreshold: 2}))
	require.NoError(t, err)
	_, err = e.BatchInsert(ctx, [][]float32{{1}, {2}, {3}}, nil, [][]byte{nil, []byte("body"), nil})
	require.NoError(t, err)
	require.NoError(t, e.Commit(ctx))
	require.NoError(t, e.Compact([]model.SegmentID{1}, 1))
	require.NoError(t, e.Close())
	m, err := manifest.NewStore(s).Load(ctx)
	require.NoError(t, err)
	seg := &m.Segments[0]
	require.True(t, seg.Graph && seg.HasPayload)
	b, err := s.Open(ctx, seg.Path)
	require.NoError(t, err)
	seg.HasPayload, seg.Size, seg.DirectoryCRC = false, b.Size(), 0
	require.NoError(t, b.Close())
	replaceManifest(t, s, m)
	_, err = OpenRemote(ctx, s, WithVersion(m.ID))
	require.ErrorIs(t, err, ErrCorrupt)
}

func TestStableLocalIndex(t *testing.T) {
	ctx := t.Context()
	home, other := t.TempDir(), t.TempDir()
	t.Chdir(home)
	db, err := OpenLocal(ctx, "index", WithDimension(1), WithMetric(distance.MetricL2))
	require.NoError(t, err)
	defer db.Close()
	_, err = db.Insert(ctx, []float32{1}, nil, nil)
	require.NoError(t, err)
	require.NoError(t, db.Commit(ctx))
	t.Chdir(other)
	id, err := db.Insert(ctx, []float32{2}, nil, []byte("second"))
	require.NoError(t, err)
	require.NoError(t, db.Commit(ctx))
	require.NoError(t, db.Close())
	require.NoDirExists(t, "index")
	t.Chdir(home)
	rd, err := OpenLocal(ctx, "index", ReadOnly(), WithVerification())
	require.NoError(t, err)
	defer rd.Close()
	rec, err := rd.Get(ctx, id)
	require.NoError(t, err)
	require.Equal(t, "second", string(rec.Payload))
}
