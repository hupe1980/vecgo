package engine

import (
	"context"
	"io"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

type payloadMeter struct {
	blobstore.BlobStore
	reads     atomic.Int64
	requested atomic.Int64
	fail      atomic.Bool
}
type measuredPayload struct {
	blobstore.Blob
	meter *payloadMeter
}

func (s *payloadMeter) Open(ctx context.Context, key string) (blobstore.Blob, error) {
	b, err := s.BlobStore.Open(ctx, key)
	if err == nil && strings.HasSuffix(key, ".payload") {
		return measuredPayload{b, s}, nil
	}
	return b, err
}
func (b measuredPayload) ReadAt(ctx context.Context, dst []byte, off int64) (int, error) {
	b.meter.reads.Add(1)
	b.meter.requested.Add(int64(len(dst)))
	if b.meter.fail.Load() {
		return 0, io.ErrUnexpectedEOF
	}
	return b.Blob.ReadAt(ctx, dst, off)
}

func (b measuredPayload) ReadRange(ctx context.Context, off, length int64) (io.ReadCloser, error) {
	b.meter.reads.Add(1)
	b.meter.requested.Add(length)
	if b.meter.fail.Load() {
		return nil, io.ErrUnexpectedEOF
	}
	return b.Blob.ReadRange(ctx, off, length)
}

func TestGetMany(t *testing.T) {
	ctx := t.Context()
	s := &payloadMeter{BlobStore: blobstore.NewMemoryStore()}
	db, err := OpenRemote(ctx, s, WithMetric(distance.MetricL2), WithDimension(2), WithDiskANNThreshold(1))
	require.NoError(t, err)
	defer db.Close()
	for i := range 10 {
		if i == 8 {
			require.NoError(t, db.Commit(ctx))
		}
		_, err = db.Insert(ctx, []float32{float32(i), 2}, metadata.Document{"i": metadata.Int(int64(i))}, []byte{byte(i)})
		require.NoError(t, err)
	}
	require.NoError(t, db.Delete(ctx, 3))
	ids := []model.ID{8, 3, 1, 1, 90, 9, 10}
	check := func(rd *Engine) {
		s.reads.Store(0)
		meta, err := rd.GetMany(ctx, ids, MetadataField)
		require.NoError(t, err)
		require.Len(t, meta, len(ids))
		require.Nil(t, meta[1])
		require.Nil(t, meta[4])
		require.Nil(t, meta[0].Vector)
		require.Nil(t, meta[0].Payload)
		require.Equal(t, metadata.Int(7), meta[0].Metadata["i"])
		require.Zero(t, s.reads.Load())
		all, err := rd.GetMany(ctx, ids)
		require.NoError(t, err)
		require.Len(t, all, len(ids))
		for i, id := range ids {
			rec, err := rd.Get(ctx, id)
			if id == 3 || id == 90 {
				require.ErrorIs(t, err, ErrNotFound)
			} else {
				require.NoError(t, err)
			}
			require.Equal(t, rec, all[i])
		}
		all[2].Vector[0] = 42
		all[2].Payload[0] = 42
		delete(all[2].Metadata, "i")
		require.Zero(t, all[3].Vector[0])
		require.Zero(t, all[3].Payload[0])
		require.Equal(t, metadata.Int(0), all[3].Metadata["i"])
	}
	check(db)
	require.NoError(t, db.Commit(ctx))
	check(db)
	require.NoError(t, db.Compact([]model.SegmentID{1, 2}, 1))
	check(db)
	rd, err := OpenRemote(ctx, s, WithVersion(2), WithBlockCacheSize(1), WithDiskCache(t.TempDir(), 1, 64))
	require.NoError(t, err)
	defer rd.Close()
	check(rd)
	require.Positive(t, s.reads.Load())
	s.fail.Store(true)
	failed, err := rd.GetMany(ctx, ids, PayloadField)
	require.ErrorIs(t, err, io.ErrUnexpectedEOF)
	require.Nil(t, failed)
	s.fail.Store(false)
	_, err = db.GetMany(ctx, ids, Field(42))
	require.ErrorIs(t, err, ErrInvalidArgument)
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	rows, err := db.GetMany(cancelled, ids)
	require.ErrorIs(t, err, context.Canceled)
	require.Nil(t, rows)
}
