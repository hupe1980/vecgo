package engine

import (
	"context"
	"fmt"
	"iter"
	"slices"

	"github.com/hupe1980/vecgo/internal/pk"
	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
)

type ScanOption func(*ScanConfig)
type ScanConfig struct {
	Filter *metadata.FilterSet
	Fields []Field
}

func WithScanFilter(f *metadata.FilterSet) ScanOption {
	return func(c *ScanConfig) { c.Filter = combineFilters(c.Filter, f) }
}

func WithScanFields(fields ...Field) ScanOption {
	selected := slices.Clone(fields)
	return func(c *ScanConfig) { c.Fields = append(c.Fields, selected...) }
}

// A scan pins both halves of the mapping. A callback can move a row to
// a new segment or close the database without invalidating the old pair.
func (e *Engine) pinScan(ctx context.Context) (*Snapshot, pk.View, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	if e.closed.Load() {
		return nil, nil, ErrClosed
	}
	snap := e.current.Load()
	e.pin(snap)
	return snap, e.pkIndex.Pin(), nil
}

func (e *Engine) releaseScan(snap *Snapshot, view pk.View) {
	e.mu.Lock()
	view.Release()
	e.mu.Unlock()
	e.unpin(snap)
}

// Scan takes a fresh view at iteration start. It never holds the engine
// lock across a yield and never prefetches the next result's payload.
func (e *Engine) Scan(ctx context.Context, opts ...ScanOption) iter.Seq2[*model.Record, error] {
	return func(yield func(*model.Record, error) bool) {
		var cfg ScanConfig
		for _, opt := range opts {
			if opt == nil {
				yield(nil, ErrInvalidArgument)
				return
			}
			opt(&cfg)
		}
		if err := cfg.Filter.Validate(); err != nil {
			yield(nil, fmt.Errorf("%w: %w", ErrInvalidArgument, err))
			return
		}
		cols, err := recordColumns(cfg.Fields)
		if err != nil {
			yield(nil, err)
			return
		}
		if err := ctx.Err(); err != nil {
			yield(nil, err)
			return
		}
		filter := cfg.Filter.Clone()
		snap, view, err := e.pinScan(ctx)
		if err != nil {
			yield(nil, err)
			return
		}
		defer e.releaseScan(snap, view)
		arena := segment.GetFetchArena()
		defer segment.PutFetchArena(arena)
		for id, loc := range view.All() {
			if err := ctx.Err(); err != nil {
				yield(nil, err)
				return
			}
			if filter != nil && len(filter.Filters) != 0 {
				seg := snap.segment(loc.SegmentID)
				if seg == nil {
					yield(nil, ErrCorrupt)
					return
				}
				match, err := seg.MatchesMetadata(ctx, uint32(loc.RowID), filter)
				if err != nil {
					yield(nil, err)
					return
				}
				if !match {
					continue
				}
			}
			rec, err := snap.readRecord(ctx, id, loc, cols, arena)
			if err != nil {
				yield(nil, err)
				return
			}
			if !yield(rec, nil) {
				return
			}
		}
		if err := ctx.Err(); err != nil {
			yield(nil, err)
		}
	}
}

func (snap *Snapshot) readRecord(ctx context.Context, id model.ID, loc model.Location, cols []string, arena *segment.FetchArena) (*model.Record, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	seg := snap.segment(loc.SegmentID)
	if seg == nil {
		return nil, fmt.Errorf("%w: segment %d missing", ErrCorrupt, loc.SegmentID)
	}
	batch, err := seg.FetchInto(ctx, []uint32{uint32(loc.RowID)}, cols, arena)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if batch.ID(0) != id {
		return nil, fmt.Errorf("%w: wrong key at %v", ErrCorrupt, loc)
	}
	rec := recordFromBatch(batch, 0)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return rec, nil
}
