package engine

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/hash"
	"github.com/hupe1980/vecgo/internal/manifest"
	"github.com/hupe1980/vecgo/internal/quantization"
	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/internal/segment/diskann"
	"github.com/hupe1980/vecgo/internal/segment/flat"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
)

type storedSegment interface {
	segment.Segment
	Dimension() int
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
	if len(ids) == 0 || level < 0 || uint64(level) > math.MaxUint32 {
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
	outputID := e.nextSegmentID()
	if next.ID == math.MaxUint64 || outputID == math.MaxUint64 {
		return ErrIDExhausted
	}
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
	out, err := e.buildSegment(ctx, outputID, level, inputs, deleted)
	if err != nil {
		return err
	}
	if out != nil {
		defer out.release()
		next.NextSegmentID = outputID + 1
		next.Segments = append(next.Segments, out.info)
		created = 1
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if err = e.writable(ctx); err != nil {
		return err
	}
	// Edits can land while the output is built. Keep space to publish them.
	active := snap.active.RowCount() > 0
	if e.lsn.Load() >= math.MaxUint64-1 ||
		(active || e.dirtyDeletes) && next.ID == math.MaxUint64-1 ||
		active && next.NextSegmentID == math.MaxUint64 {
		return ErrIDExhausted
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
func walkIDs(ctx context.Context, seg segment.Segment, info manifest.SegmentInfo, visit func(uint32, model.ID) error) error {
	n := min(seg.RowCount(), 4096)
	var crc uint32
	var buf []byte
	if info.Graph {
		buf = make([]byte, n*8)
	}
	var low, high model.ID
	rows, ids := make([]uint32, n), make([]model.ID, n)
	for start := uint32(0); start < seg.RowCount(); {
		if err := ctx.Err(); err != nil {
			return err
		}
		count := min(seg.RowCount()-start, n)
		for i := range count {
			rows[i] = start + i
		}
		clear(ids[:count])
		if err := seg.FetchIDs(ctx, rows[:count], ids[:count]); err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if info.Graph {
			for i, id := range ids[:count] {
				binary.LittleEndian.PutUint64(buf[i*8:], uint64(id))
			}
			crc = hash.ExtendCRC32C(crc, buf[:count*8])
		}
		for i := range count {
			if ids[i] == 0 {
				return ErrCorrupt
			}
			if low == 0 || ids[i] < low {
				low = ids[i]
			}
			high = max(high, ids[i])
			if err := visit(rows[i], ids[i]); err != nil {
				return err
			}
		}
		start += count
	}
	if info.Graph && crc != info.KeysCRC {
		return fmt.Errorf("%w: graph key checksum mismatch", ErrCorrupt)
	}
	if low != info.MinID || high != info.MaxID {
		return fmt.Errorf("%w: key bounds disagree with manifest", ErrCorrupt)
	}
	return ctx.Err()
}

func storedError(name string, err error) error {
	if errors.Is(err, blobstore.ErrNotFound) {
		return fmt.Errorf("%w: %s: %w", ErrCorrupt, name, err)
	}
	return fmt.Errorf("%s: %w", name, err)
}

// Open takes ownership of both objects once the descriptor passes admission.
func (e *Engine) openStored(ctx context.Context, info manifest.SegmentInfo) (segment.Segment, error) {
	blob, err := e.store.Open(ctx, info.Path)
	if err != nil {
		return nil, storedError(info.Path, err)
	}
	if blob.Size() <= 0 || blob.Size() > info.Size {
		return nil, errors.Join(ErrCorrupt, blob.Close())
	}
	var payload *segment.Payload
	if info.HasPayload {
		name := fmt.Sprintf("segment_%d.payload", info.ID)
		b, err := e.store.Open(ctx, name)
		if err != nil {
			return nil, errors.Join(storedError(name, err), blob.Close())
		}
		if b.Size() != info.Size-blob.Size() {
			return nil, errors.Join(ErrCorrupt, b.Close(), blob.Close())
		}
		payload, err = segment.OpenPayload(ctx, b, info.RowCount, info.DirectoryCRC, e.verify)
		if err != nil {
			return nil, errors.Join(storedError(name, err), blob.Close())
		}
	} else if info.Size != blob.Size() {
		return nil, errors.Join(ErrCorrupt, blob.Close())
	}
	var seg storedSegment
	if info.Graph {
		seg, err = diskann.Open(ctx, blob, diskann.WithPayload(payload), diskann.WithHeaderCRC(info.HeaderCRC), diskann.WithVerifyChecksum(e.verify))
	} else {
		seg, err = flat.Open(ctx, blob, flat.WithPayload(payload), flat.WithHeaderCRC(info.HeaderCRC), flat.WithVerifyChecksum(true), flat.WithMetadataIndex(true))
	}
	if err != nil {
		return nil, storedError(info.Path, err)
	}
	if seg.Dimension() != e.dim || seg.ID() != info.ID || seg.Metric() != e.metric || seg.RowCount() != info.RowCount {
		return nil, errors.Join(fmt.Errorf("%w: segment header mismatch", ErrCorrupt), seg.Close())
	}
	return seg, nil
}

// A nil deletion map denotes a flush. Compaction reads committed deletion
// lists, so it cannot make a newer pending delete durable accidentally.
func (e *Engine) buildSegment(ctx context.Context, id model.SegmentID, level int, inputs []segment.Segment, deleted map[model.SegmentID][]uint32) (*stagedSegment, error) {
	var object segmentBuffer
	var payload bytes.Buffer
	rows := 0
	for _, seg := range inputs {
		rows += int(seg.RowCount()) - len(deleted[seg.ID()])
	}
	if deleted == nil {
		// Flush holds the writer lock. Exclude deleted active rows from the estimate.
		rows -= e.tombstones[id].size()
	}
	if rows == 0 {
		return nil, nil
	}
	if rows < 0 || uint64(rows) > math.MaxUint32 || rows > math.MaxInt/e.dim/4 {
		return nil, fmt.Errorf("%w: segment too large", ErrInvalidArgument)
	}
	threshold := e.compactionConfig.DiskANNThreshold
	if threshold <= 0 {
		threshold = 10000
	}
	var add func(model.ID, []float32, metadata.Document, []byte) error
	var finish func(context.Context) error
	graph := deleted != nil && rows >= threshold && e.metric == distance.MetricL2 && e.quantizationType != quantization.TypeSQ8
	if graph {
		g := e.compactionConfig.DiskANNOptions
		opts := diskann.Options{R: g.R, L: g.L, Alpha: g.Alpha, PQSubvectors: g.PQSubvectors, PQCentroids: g.PQCentroids, QuantizationType: e.quantizationType, ResourceController: e.resourceController}
		if opts.QuantizationType == quantization.TypePQ && opts.PQSubvectors == 0 {
			opts.PQSubvectors = min(math.MaxUint16, max(1, e.dim/8))
			for e.dim%opts.PQSubvectors != 0 {
				opts.PQSubvectors--
			}
		}
		w := diskann.NewWriter(&object, &payload, uint64(id), e.dim, e.metric, opts)
		add, finish = w.Add, w.Write
	} else {
		partitions, quant := 0, flat.QuantizationNone
		if deleted != nil {
			partitions = rows / 8192
			if e.quantizationType == quantization.TypeSQ8 {
				quant = flat.QuantizationSQ8
			}
		}
		w := flat.NewWriter(&object, &payload, id, e.dim, e.metric, partitions, quant)
		w.Reserve(rows)
		add, finish = w.Add, w.Flush
	}
	info := manifest.SegmentInfo{ID: id, Level: level, Path: fmt.Sprintf("segment_%d.bin", id)}
	for _, seg := range inputs {
		skip := deleted[seg.ID()]
		var ordinal uint32
		err := seg.Iterate(ctx, func(row uint32, key model.ID, v []float32, md metadata.Document, p []byte) error {
			if deleted == nil {
				loc, ok := e.pkIndex.Get(key)
				if !ok || loc.SegmentID != id || uint32(loc.RowID) != row {
					return nil
				}
			} else {
				if row != ordinal || row >= seg.RowCount() {
					return fmt.Errorf("%w: unexpected row %d in segment %d", ErrCorrupt, row, seg.ID())
				}
				ordinal++
				if _, found := slices.BinarySearch(skip, row); found {
					return nil
				}
				if err := e.checkVector(v, ErrCorrupt); err != nil {
					return err
				}
			}
			if int(info.RowCount) >= rows {
				return fmt.Errorf("%w: extra live row building segment %d", ErrCorrupt, id)
			}
			if err := add(key, v, md, p); err != nil {
				return err
			}
			if info.RowCount == 0 || key < info.MinID {
				info.MinID = key
			}
			info.MaxID = max(info.MaxID, key)
			info.RowCount++
			return nil
		})
		if err != nil {
			return nil, err
		}
		if deleted != nil && ordinal != seg.RowCount() {
			return nil, fmt.Errorf("%w: incomplete iteration of segment %d", ErrCorrupt, seg.ID())
		}
	}
	if int(info.RowCount) != rows {
		return nil, fmt.Errorf("%w: segment %d produced %d of %d live rows", ErrCorrupt, id, info.RowCount, rows)
	}
	if err := finish(ctx); err != nil {
		return nil, err
	}
	info.Size = int64(len(object.data)) + int64(payload.Len())
	info.HasPayload = payload.Len() > 0
	info.Graph = graph
	if graph {
		header, err := diskann.DecodeHeader(object.data)
		if err != nil {
			return nil, err
		}
		if header.PKOffset > uint64(len(object.data)) || (uint64(len(object.data))-header.PKOffset)/8 < uint64(info.RowCount) {
			return nil, ErrCorrupt
		}
		info.HeaderCRC = hash.CRC32C(object.data[:diskann.HeaderSize])
		info.KeysCRC = hash.CRC32C(object.data[header.PKOffset : header.PKOffset+8*uint64(info.RowCount)])
	} else {
		info.HeaderCRC = hash.CRC32C(object.data[:flat.HeaderSize])
	}
	if info.HasPayload {
		info.DirectoryCRC = hash.CRC32C(payload.Bytes()[:int(info.RowCount)*segment.PayloadEntrySize])
	}
	if err := e.putSegment(ctx, info.Path, object.data); err != nil {
		return nil, fmt.Errorf("store segment: %w", err)
	}
	if info.HasPayload {
		if err := e.putSegment(ctx, fmt.Sprintf("segment_%d.payload", id), payload.Bytes()); err != nil {
			return nil, fmt.Errorf("store payload: %w", err)
		}
	}
	seg, err := e.openStored(ctx, info)
	if err != nil {
		return nil, err
	}
	out := &stagedSegment{info: info, seg: seg, ids: make([]model.ID, info.RowCount)}
	err = walkIDs(ctx, seg, info, func(row uint32, key model.ID) error { out.ids[row] = key; return nil })
	if err != nil {
		out.release()
		return nil, err
	}
	return out, nil
}

// A late remote write could overwrite a later attempt at the same staging key.
func (e *Engine) putSegment(ctx context.Context, key string, data []byte) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	err := e.store.Put(ctx, key, data)
	if manifest.WriteUncertain(err) {
		e.publicationUnknown.Store(true)
		return errors.Join(ErrPublicationUnknown, err)
	}
	return err
}
