package engine

import (
	"cmp"
	"context"
	"fmt"
	"slices"
	"time"

	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/model"
)

// Field identifies a column to copy from a record.
type Field uint8

const (
	VectorField Field = iota + 1
	MetadataField
	PayloadField
	IDField
)

// A nil selection asks the segment for everything. A non-nil empty
// selection requests just the ID, which is present in every result.
func recordColumns(fields []Field) ([]string, error) {
	if len(fields) == 0 {
		return nil, nil
	}
	cols := []string{}
	for _, f := range fields {
		var col string
		switch f {
		case VectorField:
			col = segment.ColVector
		case MetadataField:
			col = segment.ColMetadata
		case PayloadField:
			col = segment.ColPayload
		case IDField:
			continue
		default:
			return nil, fmt.Errorf("%w: unknown field %d", ErrInvalidArgument, f)
		}
		if len(cols) == 0 {
			cols = make([]string, 0, 3)
		}
		if !slices.Contains(cols, col) {
			cols = append(cols, col)
		}
	}
	return cols, nil
}

// Get resolves the key before releasing the lock for storage access.
func (e *Engine) Get(ctx context.Context, id model.ID, fields ...Field) (rec *model.Record, err error) {
	start := time.Now()
	defer func() { e.metrics.OnGet(time.Since(start), err) }()
	cols, err := recordColumns(fields)
	if err != nil {
		return nil, err
	}
	view, err := e.beginRead(ctx)
	if err != nil {
		return nil, err
	}
	defer view.release()
	loc, ok := e.pkIndex.Get(id)
	if !ok {
		return nil, fmt.Errorf("%w: id %d", ErrNotFound, id)
	}
	if cols != nil && len(cols) == 0 {
		return &model.Record{ID: id}, nil
	}
	view.detach()
	arena := segment.GetFetchArena()
	defer segment.PutFetchArena(arena)
	return e.readRecord(ctx, view.snap, id, loc, cols, arena)
}

// GetMany uses one read view. Grouping by location keeps segment reads
// together while slot preserves order, including repeated and absent keys.
func (e *Engine) GetMany(ctx context.Context, ids []model.ID, fields ...Field) ([]*model.Record, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	cols, err := recordColumns(fields)
	if err != nil {
		return nil, err
	}
	view, err := e.beginRead(ctx)
	if err != nil {
		return nil, err
	}
	defer view.release()
	if cols != nil && len(cols) == 0 {
		// The live index already answers membership. Preserve caller order
		// directly, without sorting locations or consulting immutable rows.
		out := make([]*model.Record, len(ids))
		for i, id := range ids {
			if i%256 == 0 && ctx.Err() != nil {
				return nil, ctx.Err()
			}
			if _, ok := e.pkIndex.Get(id); ok {
				out[i] = &model.Record{ID: id}
			}
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		return out, nil
	}
	requests, err := view.resolve(ctx, ids)
	if err != nil {
		return nil, err
	}
	out := make([]*model.Record, len(ids))
	if len(requests) == 0 {
		return out, nil
	}

	arena := segment.GetFetchArena()
	defer segment.PutFetchArena(arena)
	limit := 256
	if vector, _, _ := segment.SelectedColumns(cols); vector {
		limit = vectorBatchSize(e.dim)
	}
	rows := make([]uint32, 0, min(limit, len(requests)))
	for len(requests) > 0 {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		sid := requests[0].loc.SegmentID
		seg := view.snap.segment(sid)
		if seg == nil {
			return nil, fmt.Errorf("%w: missing segment %d", ErrCorrupt, sid)
		}
		// Include the complete run of the last row, even across a page boundary.
		rows = rows[:0]
		count := 0
		for _, req := range requests {
			if req.loc.SegmentID != sid {
				break
			}
			if count%256 == 0 && ctx.Err() != nil {
				return nil, ctx.Err()
			}
			row := uint32(req.loc.RowID)
			if len(rows) == 0 || rows[len(rows)-1] != row {
				if len(rows) == cap(rows) {
					break
				}
				rows = append(rows, row)
			}
			count++
		}
		batch, err := e.fetchRecords(ctx, seg, rows, cols, arena)
		if err != nil {
			return nil, err
		}

		row := -1
		for i, r := range requests[:count] {
			if i%64 == 0 && ctx.Err() != nil {
				return nil, ctx.Err()
			}
			repeated := i > 0 && r.loc == requests[i-1].loc
			if !repeated {
				row++
			}
			if batch.ID(row) != ids[r.slot] {
				return nil, fmt.Errorf("%w: wrong key at %v", ErrCorrupt, r.loc)
			}
			rec := recordFromBatch(batch, row)
			if repeated {
				rec.Payload = slices.Clone(rec.Payload)
			}
			out[r.slot] = rec
		}
		requests = requests[count:]
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

// FetchInto supplies an owned body per physical row. The arena lends the
// vector and metadata until the next batch.
func recordFromBatch(batch *segment.SimpleRecordBatch, i int) *model.Record {
	return &model.Record{ID: batch.ID(i), Vector: slices.Clone(batch.Vector(i)), Payload: batch.Payload(i), Metadata: batch.Metadata(i).Clone()}
}

type lookup struct {
	slot int
	loc  model.Location
}

// resolve captures one live selection. For a nonempty result the caller
// owns a pin and can read the sorted rows without blocking writers.
func (view *readView) resolve(ctx context.Context, ids []model.ID) ([]lookup, error) {
	requests := make([]lookup, 0, len(ids))
	for i, id := range ids {
		if i%256 == 0 && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if loc, ok := view.engine.pkIndex.Get(id); ok {
			requests = append(requests, lookup{i, loc})
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(requests) == 0 {
		return nil, nil
	}
	view.detach()
	slices.SortFunc(requests, func(a, b lookup) int {
		if c := cmp.Compare(a.loc.SegmentID, b.loc.SegmentID); c != 0 {
			return c
		}
		return cmp.Compare(a.loc.RowID, b.loc.RowID)
	})
	return requests, ctx.Err()
}

// Keep borrowed vector scratch within 4 MiB, or one row if it is wider.
func vectorBatchSize(dim int) int {
	return min(256, max(1, (1<<20)/dim))
}

// Check borrowed vectors once per physical row before copying them into
// results. SearchIDs checks dimensions and scores during scoring instead.
func (e *Engine) fetchRecords(ctx context.Context, seg segment.Segment, rows []uint32, cols []string, arena *segment.FetchArena) (*segment.SimpleRecordBatch, error) {
	b, err := fetchRows(ctx, seg, rows, cols, arena)
	if err != nil {
		return nil, err
	}
	for i, vec := range b.Vectors {
		if err := e.checkVector(vec, ErrCorrupt); err != nil {
			return nil, fmt.Errorf("segment %d row %d: %w", seg.ID(), rows[i], err)
		}
	}
	return b, nil
}

// Validate requested columns before any caller indexes into a borrowed batch.
func fetchRows(ctx context.Context, seg segment.Segment, rows []uint32, cols []string, arena *segment.FetchArena) (*segment.SimpleRecordBatch, error) {
	batch, err := seg.FetchInto(ctx, rows, cols, arena)
	if err != nil {
		return nil, err
	}
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	v, m, p := segment.SelectedColumns(cols)
	n := len(rows)
	valid := func(selected bool, count int) bool { return selected && count == n || !selected && count == 0 }
	if batch == nil || batch.RowCount() != n ||
		!valid(v, len(batch.Vectors)) || !valid(m, len(batch.Metadatas)) || !valid(p, len(batch.Payloads)) {
		return nil, fmt.Errorf("%w: invalid column counts from segment %d", ErrCorrupt, seg.ID())
	}
	return batch, nil
}
