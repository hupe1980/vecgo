package engine

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
)

func (e *Engine) validateRecord(vec []float32, doc metadata.Document) error {
	if err := e.validateVector(vec); err != nil {
		return err
	}
	if err := e.schema.Validate(doc); err != nil {
		return fmt.Errorf("%w: %w", ErrInvalidArgument, err)
	}
	return nil
}

// finishWrite releases the writer before invoking host code.
func (e *Engine) finishWrite() {
	if e.closed.Load() {
		e.mu.Unlock()
		return
	}
	size := e.current.Load().active.Size()
	limit := e.flushConfig.MaxMemTableSize
	e.mu.Unlock()
	if size >= limit {
		select {
		case e.flushCh <- struct{}{}:
		default:
		}
	}
	e.metrics.OnMemTableStatus(size, float64(size)/float64(limit))
}

func (e *Engine) indexText(id model.ID, doc metadata.Document) error {
	if e.lexicalIndex != nil {
		if text := doc[e.lexicalField].StringValue(); text != "" {
			if err := e.lexicalIndex.Add(id, text); err != nil {
				return fmt.Errorf("index text for %d: %w", id, errors.Join(err, e.lexicalIndex.Delete(id)))
			}
		}
	}
	return nil
}

// Insert adds a record to the live graph. Commit publishes it.
func (e *Engine) Insert(ctx context.Context, vec []float32, doc metadata.Document, payload []byte) (id model.ID, err error) {
	start := time.Now()
	defer func() { e.metrics.OnInsert(time.Since(start), err) }()
	if err = e.writable(ctx); err != nil {
		return 0, err
	}
	if err = e.validateRecord(vec, doc); err != nil {
		return 0, err
	}
	e.mu.Lock()
	defer e.finishWrite()
	if err = e.writable(ctx); err != nil {
		return 0, err
	}
	return e.insertLocked(ctx, vec, doc, payload)
}

func (e *Engine) insertLocked(ctx context.Context, vec []float32, doc metadata.Document, payload []byte) (model.ID, error) {
	active := e.current.Load().active
	id := model.ID(e.nextID.Add(1))
	row, err := active.InsertWithPayload(ctx, id, vec, doc, payload)
	if err != nil {
		return 0, err
	}
	lsn := e.lsn.Add(1)
	if err := e.indexText(id, doc); err != nil {
		e.tombstones[active.ID()].MarkDeleted(uint32(row), lsn)
		return 0, err
	}
	e.pkIndex.Upsert(id, model.Location{SegmentID: active.ID(), RowID: row}, lsn)
	return id, nil
}

// BatchInsert validates all records and builds their graph links in parallel by shard.
func (e *Engine) BatchInsert(ctx context.Context, vectors [][]float32, mds []metadata.Document, payloads [][]byte) ([]model.ID, error) {
	return e.insertMany(ctx, vectors, mds, payloads, false)
}

// BatchInsertDeferred skips graph construction for imports. Searches score
// the active table exhaustively until it is flushed.
func (e *Engine) BatchInsertDeferred(ctx context.Context, vectors [][]float32, mds []metadata.Document, payloads [][]byte) ([]model.ID, error) {
	return e.insertMany(ctx, vectors, mds, payloads, true)
}

func (e *Engine) insertMany(ctx context.Context, vectors [][]float32, mds []metadata.Document, payloads [][]byte, deferred bool) ([]model.ID, error) {
	if err := e.writable(ctx); err != nil {
		return nil, err
	}
	n := len(vectors)
	if mds != nil && len(mds) != n {
		return nil, fmt.Errorf("%w: metadata count mismatch: expected %d, got %d", ErrInvalidArgument, n, len(mds))
	}
	if payloads != nil && len(payloads) != n {
		return nil, fmt.Errorf("%w: payload count mismatch: expected %d, got %d", ErrInvalidArgument, n, len(payloads))
	}
	if n == 0 {
		return nil, nil
	}
	for i, vec := range vectors {
		var doc metadata.Document
		if mds != nil {
			doc = mds[i]
		}
		if err := e.validateRecord(vec, doc); err != nil {
			return nil, fmt.Errorf("record %d: %w", i, err)
		}
	}
	e.mu.Lock()
	defer e.finishWrite()
	if err := e.writable(ctx); err != nil {
		return nil, err
	}
	active := e.current.Load().active
	ids := make([]model.ID, n)
	first := e.nextID.Add(uint64(n)) - uint64(n) + 1
	for i := range ids {
		ids[i] = model.ID(first + uint64(i))
	}
	rows, err := active.InsertBatch(ctx, ids, vectors, mds, payloads, deferred)
	lsn := e.lsn.Add(1)
	if err == nil && e.lexicalIndex != nil && mds != nil {
		for i, doc := range mds {
			if err = e.indexText(ids[i], doc); err != nil {
				for _, id := range ids[:i] {
					if undo := e.lexicalIndex.Delete(id); undo != nil {
						err = errors.Join(err, undo)
					}
				}
				break
			}
		}
	}
	if err != nil {
		// Other shards may already have completed. Exclude every inserted row
		// before making the table available for queries or a subsequent flush.
		for i, row := range rows {
			if key, ok := active.GetID(ctx, uint32(row)); ok && key == ids[i] {
				e.tombstones[active.ID()].MarkDeleted(uint32(row), lsn)
			}
		}
		return nil, err
	}
	for i, id := range ids {
		e.pkIndex.Upsert(id, model.Location{SegmentID: active.ID(), RowID: rows[i]}, lsn)
	}
	return ids, nil
}

// Delete is idempotent. Commit publishes the deletion.
func (e *Engine) Delete(ctx context.Context, id model.ID) (err error) {
	start := time.Now()
	defer func() { e.metrics.OnDelete(time.Since(start), err) }()
	return e.BatchDelete(ctx, []model.ID{id})
}

// BatchDelete removes records in order. Missing IDs are skipped.
func (e *Engine) BatchDelete(ctx context.Context, ids []model.ID) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if err := e.writable(ctx); err != nil {
		return err
	}
	for _, id := range ids {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := e.deleteLocked(id); err != nil {
			return err
		}
	}
	return nil
}

func (e *Engine) deleteLocked(id model.ID) error {
	loc, exists := e.pkIndex.Get(id, e.lsn.Load())
	if !exists {
		return nil
	}
	if e.lexicalIndex != nil {
		if err := e.lexicalIndex.Delete(id); err != nil {
			return fmt.Errorf("delete text for %d: %w", id, err)
		}
	}
	lsn := e.lsn.Add(1)
	e.tombstones[loc.SegmentID].MarkDeleted(uint32(loc.RowID), lsn)
	e.pkIndex.Delete(id, lsn)
	e.dirtyDeletes = true
	return nil
}
