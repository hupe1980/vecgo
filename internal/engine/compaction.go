package engine

import (
	"context"
	"encoding/binary"
	"fmt"
	"slices"
	"time"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/cache"
	"github.com/hupe1980/vecgo/internal/manifest"
	"github.com/hupe1980/vecgo/internal/quantization"
	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/internal/segment/diskann"
	"github.com/hupe1980/vecgo/internal/segment/flat"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
)

// openSegment opens a segment file, detecting its type (Flat or DiskANN) via magic number.
type storedSegment interface {
	segment.Segment
	Dimension() int
}

func openSegment(ctx context.Context, st blobstore.BlobStore, name string, c cache.BlockCache, payloadBlob blobstore.Blob) (storedSegment, error) {
	blob, err := st.Open(ctx, name)
	if err != nil {
		return nil, err
	}

	// Read magic
	b := make([]byte, 4)
	if _, err := blob.ReadAt(ctx, b, 0); err != nil {
		_ = blob.Close() // Intentionally ignore: cleanup path
		return nil, err
	}
	magic := binary.LittleEndian.Uint32(b)

	switch magic {
	case flat.MagicNumber:
		opts := []flat.Option{
			flat.WithBlockCache(c),
			flat.WithMetadataIndex(true), // Enable inverted index for fast filtered search
		}
		if payloadBlob != nil {
			opts = append(opts, flat.WithPayloadBlob(payloadBlob))
		}
		return flat.Open(ctx, blob, opts...)
	case diskann.MagicNumber:
		opts := []diskann.Option{diskann.WithBlockCache(c)}
		if payloadBlob != nil {
			opts = append(opts, diskann.WithPayloadBlob(payloadBlob))
		}
		return diskann.Open(ctx, blob, opts...)
	default:
		_ = blob.Close() // Intentionally ignore: cleanup path
		return nil, fmt.Errorf("unknown segment magic: 0x%x", magic)
	}
}

// Compact merges already published segments into a new version.
func (e *Engine) Compact(ids []model.SegmentID, level int) error {
	return e.CompactWithContext(context.Background(), ids, level)
}

func (e *Engine) CompactWithContext(ctx context.Context, ids []model.SegmentID, level int) (err error) {
	start := time.Now()
	dropped, created := 0, 0
	defer func() { e.metrics.OnCompaction(time.Since(start), dropped, created, err) }()
	if err := e.beginMaintenance(ctx); err != nil {
		return err
	}
	defer e.endMaintenance()
	if err = e.writable(ctx); err != nil {
		return err
	}
	if len(ids) == 0 || level < 0 {
		return ErrInvalidArgument
	}
	snap := e.current.Load()
	inputs := make([]segment.Segment, 0, len(ids))
	deleted := make(map[model.SegmentID][]uint32, len(ids))
	for _, id := range ids {
		_, dup := deleted[id]
		if dup || snap.segments[id] == nil {
			return fmt.Errorf("%w: duplicate or unknown segment %d", ErrInvalidArgument, id)
		}
		deleted[id] = nil
		inputs = append(inputs, snap.segments[id])
	}
	next := *e.manifest
	next.Segments = make([]manifest.SegmentInfo, 0, len(next.Segments)-len(ids)+1)
	for _, info := range e.manifest.Segments {
		if _, ok := deleted[info.ID]; ok {
			deleted[info.ID] = info.Deleted
			dropped += len(info.Deleted)
		} else {
			next.Segments = append(next.Segments, info)
		}
	}
	// Maintenance keeps the input handles alive while foreground writes continue.
	out, err := e.buildSegment(ctx, next.NextSegmentID, level, inputs, deleted)
	if err != nil {
		return err
	}
	if out != nil {
		defer out.release()
		next.NextSegmentID++
		next.Segments = append(next.Segments, out.info)
		created = 1
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if err = e.writable(ctx); err != nil {
		return err
	}
	next.MaxLSN = e.lsn.Load() + 1
	if err = e.publish(ctx, &next); err != nil {
		return err
	}
	e.install(&next, out, nil, ids)
	return nil
}

type stagedSegment struct {
	info manifest.SegmentInfo
	seg  segment.Segment
	ids  []model.ID
}

func (s *stagedSegment) release() {
	if s.seg != nil {
		_ = s.seg.Close()
	}
}

// Both writers can change physical order. Read the output ID column once
// instead of trying to reproduce each writer's permutation in the engine.
func walkIDs(ctx context.Context, seg segment.Segment, visit func(uint32, model.ID) error) error {
	n := min(seg.RowCount(), 4096)
	rows, ids := make([]uint32, n), make([]model.ID, n)
	for start := uint32(0); start < seg.RowCount(); {
		if err := ctx.Err(); err != nil {
			return err
		}
		count := min(seg.RowCount()-start, n)
		for i := range count {
			rows[i] = start + i
		}
		if err := seg.FetchIDs(ctx, rows[:count], ids[:count]); err != nil {
			return err
		}
		for i := range count {
			if err := visit(rows[i], ids[i]); err != nil {
				return err
			}
		}
		start += count
	}
	return nil
}

func (e *Engine) openStored(ctx context.Context, info manifest.SegmentInfo) (segment.Segment, error) {
	var payload blobstore.Blob
	if info.HasPayload {
		b, err := e.store.Open(ctx, fmt.Sprintf("segment_%d.payload", info.ID))
		if err != nil {
			return nil, fmt.Errorf("open payload: %w", err)
		}
		payload = b
	}
	seg, err := openSegment(ctx, e.store, info.Path, e.blockCache, payload)
	if err != nil {
		if payload != nil {
			_ = payload.Close()
		}
		return nil, err
	}
	if seg.Dimension() != e.dim || seg.ID() != info.ID || seg.Metric() != e.metric || seg.RowCount() != info.RowCount {
		_ = seg.Close()
		return nil, fmt.Errorf("%w: segment header mismatch", ErrCorrupt)
	}
	return seg, nil
}

// A nil deletion map denotes a flush. Compaction reads committed deletion
// lists, so it cannot make a newer pending delete durable accidentally.
func (e *Engine) buildSegment(ctx context.Context, id model.SegmentID, level int, inputs []segment.Segment, deleted map[model.SegmentID][]uint32) (*stagedSegment, error) {
	var data, payload SeekableBuffer
	rows := 0
	for _, seg := range inputs {
		rows += int(seg.RowCount()) - len(deleted[seg.ID()])
	}
	if rows == 0 {
		return nil, nil
	}
	threshold := e.compactionConfig.DiskANNThreshold
	if threshold <= 0 {
		threshold = 10000
	}
	var add func(model.ID, []float32, metadata.Document, []byte) error
	var finish func(context.Context) error
	if deleted != nil && rows >= threshold && e.metric == distance.MetricL2 && e.quantizationType != quantization.TypeSQ8 {
		opts := e.compactionConfig.DiskANNOptions
		if opts == (diskann.Options{}) {
			opts = diskann.DefaultOptions()
		}
		if e.quantizationType != quantization.TypeNone {
			opts.QuantizationType = e.quantizationType
		}
		if opts.QuantizationType == quantization.TypePQ && opts.PQSubvectors == 0 {
			opts.PQSubvectors = max(1, e.dim/8)
			for e.dim%opts.PQSubvectors != 0 {
				opts.PQSubvectors--
			}
		}
		opts.ResourceController = e.resourceController
		w := diskann.NewWriter(&data, &payload, uint64(id), e.dim, e.metric, opts)
		add, finish = w.Add, w.Write
	} else {
		partitions, quant := 0, flat.QuantizationNone
		if deleted != nil {
			partitions = rows / 8192
			quant = e.compactionConfig.FlatQuantizationType
			if e.quantizationType == quantization.TypeSQ8 {
				quant = flat.QuantizationSQ8
			}
		}
		w := flat.NewWriter(&data, &payload, id, e.dim, e.metric, partitions, quant)
		add, finish = w.Add, w.Flush
	}
	info := manifest.SegmentInfo{ID: id, Level: level, Path: fmt.Sprintf("segment_%d.bin", id)}
	stats := manifest.NewStatsCollector(e.dim, e.dim <= 256)
	for _, seg := range inputs {
		skip := deleted[seg.ID()]
		err := seg.Iterate(ctx, func(row uint32, key model.ID, v []float32, md metadata.Document, p []byte) error {
			if deleted == nil {
				loc, ok := e.pkIndex.Get(key, e.lsn.Load())
				if !ok || loc.SegmentID != id || uint32(loc.RowID) != row {
					return nil
				}
			} else if _, found := slices.BinarySearch(skip, row); found {
				return nil
			}
			if err := add(key, v, md, p); err != nil {
				return err
			}
			if info.RowCount == 0 || key < info.MinID {
				info.MinID = key
			}
			info.MaxID = max(info.MaxID, key)
			info.RowCount++
			stats.Add(v, md)
			return nil
		})
		if err != nil {
			return nil, err
		}
	}
	if info.RowCount == 0 {
		return nil, nil
	}
	if err := finish(ctx); err != nil {
		return nil, err
	}
	info.Stats = stats.Finalize()
	info.Size = int64(len(data.Bytes()) + len(payload.Bytes()))
	info.HasPayload = len(payload.Bytes()) > 0
	if err := e.store.Put(ctx, info.Path, data.Bytes()); err != nil {
		return nil, fmt.Errorf("store segment: %w", err)
	}
	if info.HasPayload {
		if err := e.store.Put(ctx, fmt.Sprintf("segment_%d.payload", id), payload.Bytes()); err != nil {
			return nil, fmt.Errorf("store payload: %w", err)
		}
	}
	seg, err := e.openStored(ctx, info)
	if err != nil {
		return nil, err
	}
	out := &stagedSegment{info: info, seg: seg, ids: make([]model.ID, info.RowCount)}
	err = walkIDs(ctx, seg, func(row uint32, key model.ID) error { out.ids[row] = key; return nil })
	if err != nil {
		out.release()
		return nil, err
	}
	return out, nil
}
