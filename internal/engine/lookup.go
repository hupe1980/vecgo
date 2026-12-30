package engine

import (
	"cmp"
	"context"
	"fmt"
	"slices"

	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/model"
)

// Field identifies a column to copy from a record.
type Field uint8

const (
	VectorField Field = iota + 1
	MetadataField
	PayloadField
)

// GetMany uses one read view. Grouping by location keeps segment reads
// together while slot preserves order, including repeated and absent keys.
func (e *Engine) GetMany(ctx context.Context, ids []model.ID, fields ...Field) ([]*model.Record, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var cols []string
	for _, f := range fields {
		switch f {
		case VectorField:
			cols = append(cols, segment.ColVector)
		case MetadataField:
			cols = append(cols, segment.ColMetadata)
		case PayloadField:
			cols = append(cols, segment.ColPayload)
		default:
			return nil, fmt.Errorf("%w: unknown field %d", ErrInvalidArgument, f)
		}
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed.Load() {
		return nil, ErrClosed
	}
	snap, lsn := e.current.Load(), e.lsn.Load()
	type lookup struct {
		slot int
		loc  model.Location
	}
	requests := make([]lookup, 0, len(ids))
	for i, id := range ids {
		if i%256 == 0 && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if loc, ok := e.pkIndex.Get(id, lsn); ok {
			requests = append(requests, lookup{i, loc})
		}
	}
	slices.SortFunc(requests, func(a, b lookup) int {
		if c := cmp.Compare(a.loc.SegmentID, b.loc.SegmentID); c != 0 {
			return c
		}
		return cmp.Compare(a.loc.RowID, b.loc.RowID)
	})
	out := make([]*model.Record, len(ids))
	if len(requests) == 0 {
		return out, nil
	}
	arena := segment.GetFetchArena()
	defer segment.PutFetchArena(arena)
	rows := make([]uint32, 0, min(256, len(requests)))
	for len(requests) > 0 {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		sid := requests[0].loc.SegmentID
		seg := snap.segment(sid)
		if seg == nil {
			return nil, fmt.Errorf("%w: missing segment %d", ErrCorrupt, sid)
		}
		rows = rows[:0]
		for _, r := range requests {
			if r.loc.SegmentID != sid || len(rows) == cap(rows) {
				break
			}
			rows = append(rows, uint32(r.loc.RowID))
		}
		batch, err := seg.FetchInto(ctx, rows, cols, arena)
		if err != nil {
			return nil, err
		}
		for i, r := range requests[:len(rows)] {
			if batch.ID(i) != ids[r.slot] {
				return nil, fmt.Errorf("%w: wrong key at %v", ErrCorrupt, r.loc)
			}
			out[r.slot] = copyRecord(batch, i)
		}
		requests = requests[len(rows):]
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

func copyRecord(batch segment.RecordBatch, i int) *model.Record {
	return &model.Record{ID: batch.ID(i), Vector: slices.Clone(batch.Vector(i)), Payload: copyPayload(batch.Payload(i)), Metadata: batch.Metadata(i).Clone()}
}

// Stored payload offsets cannot distinguish nil from empty.
func copyPayload(b []byte) []byte {
	if len(b) == 0 {
		return nil
	}
	return slices.Clone(b)
}
