package engine

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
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

func (e *Engine) indexText(id model.ID, text string) error {
	if text != "" {
		if err := e.lexicalIndex.Add(id, text); err != nil {
			return fmt.Errorf("index text for %d: %w", id, errors.Join(err, e.deleteText(id)))
		}
	}
	return nil
}

// Delete can fail after modifying the index. Until a rebuild, neither
// ranking may silently rely on that uncertain state.
func (e *Engine) deleteText(id model.ID) error {
	if err := e.lexicalIndex.Delete(id); err != nil {
		e.lexicalErr = fmt.Errorf("%w: delete text for %d: %w", ErrLexicalUnavailable, id, err)
		return e.lexicalErr
	}
	return nil
}

// Insert adds a record to the active table. Commit publishes it.
func (e *Engine) Insert(ctx context.Context, vec []float32, doc metadata.Document, payload []byte) (id model.ID, err error) {
	start := time.Now()
	defer func() { e.metrics.OnInsert(time.Since(start), err) }()
	if err = e.writable(ctx); err != nil {
		return 0, err
	}
	return e.insert(ctx, 0, vec, doc, payload)
}

// Replace uses the live original as a precondition. A concurrent edit of the
// same ID cannot silently replace a newer edition.
func (e *Engine) Replace(ctx context.Context, old model.ID, vec []float32, doc metadata.Document, payload []byte) (model.ID, error) {
	if err := e.writable(ctx); err != nil {
		return 0, err
	}
	if old == 0 {
		return 0, fmt.Errorf("%w: expected a positive record ID", ErrInvalidArgument)
	}
	return e.insert(ctx, old, vec, doc, payload)
}

func (e *Engine) insert(ctx context.Context, old model.ID, vec []float32, doc metadata.Document, payload []byte) (model.ID, error) {
	if err := e.validateRecord(vec, doc); err != nil {
		return 0, err
	}
	e.mu.Lock()
	defer e.finishWrite()
	if err := e.writable(ctx); err != nil {
		return 0, err
	}
	if old != 0 && e.lexicalErr != nil {
		return 0, e.lexicalErr
	}
	return e.insertLocked(ctx, vec, doc, payload, old)
}

// An edit needs a sequence number and must leave room to publish it.
func (e *Engine) canEdit() bool {
	return e.lsn.Load() < math.MaxUint64-1 && e.manifest.ID < math.MaxUint64
}

// All callers hold the writer lock. Check the entire range before
// advancing the watermark, including for parallel imports.
func (e *Engine) reserveIDs(n uint64) (model.ID, error) {
	if n > math.MaxUint64-e.lastID || !e.canEdit() || e.nextSegmentID() == math.MaxUint64 {
		return 0, ErrIDExhausted
	}
	first := e.lastID + 1
	e.lastID += n
	return model.ID(first), nil
}

// A nonzero old ID makes this a conditional replacement. Staging and
// retirement share one sequence so a final sequence remains for commit.
func (e *Engine) insertLocked(ctx context.Context, vec []float32, doc metadata.Document, payload []byte, old model.ID) (model.ID, error) {
	var prev model.Location
	if old != 0 {
		var ok bool
		if prev, ok = e.pkIndex.Get(old); !ok {
			return 0, fmt.Errorf("%w: id %d", ErrNotFound, old)
		}
	}
	active := e.current.Load().active
	id, err := e.reserveIDs(1)
	if err != nil {
		return 0, err
	}
	row, err := active.InsertWithPayload(ctx, id, vec, doc, payload)
	if err != nil {
		return 0, err
	}
	e.lsn.Add(1)
	if e.lexicalIndex != nil {
		text := doc[e.lexicalField].StringValue()
		err = e.indexText(id, text)
		if err == nil && old != 0 {
			// Successful deletion is irreversible. Do not observe a later cancellation.
			err = ctx.Err()
			if err == nil {
				err = e.deleteText(old)
			}
			if err != nil && text != "" {
				err = errors.Join(err, e.deleteText(id))
			}
		}
	} else if old != 0 {
		err = ctx.Err()
	}
	if err != nil {
		e.markDeleted(active.ID(), uint32(row))
		return 0, err
	}
	e.pkIndex.Upsert(id, model.Location{SegmentID: active.ID(), RowID: row})
	if old != 0 {
		e.retire(old, prev)
	}
	return id, nil
}

// BatchInsert validates all records and inserts them in parallel by shard.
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
		if err := ctx.Err(); err != nil {
			return nil, err
		}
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
	first, err := e.reserveIDs(uint64(n))
	if err != nil {
		return nil, err
	}
	ids := make([]model.ID, n)
	for i := range ids {
		ids[i] = first + model.ID(i)
	}
	rows, err := active.InsertBatch(ctx, ids, vectors, mds, payloads, deferred)
	e.lsn.Add(1)
	indexed := 0
	var texts []string
	if err == nil && e.lexicalIndex != nil {
		// Capture the same text already stored by the shards before the first
		// callback can modify a later document or its rollback decision.
		texts = make([]string, len(mds))
		for i, doc := range mds {
			texts[i] = doc[e.lexicalField].StringValue()
		}
		for i, text := range texts {
			if err = ctx.Err(); err != nil {
				break
			}
			if err = e.indexText(ids[i], text); err != nil {
				break
			}
			indexed++
		}
	}
	// This is the last cancellation point. Once publication to the live
	// map starts, the entire group must become visible together.
	if err == nil {
		err = ctx.Err()
	}
	if err != nil {
		for i, id := range ids[:indexed] {
			if texts[i] == "" {
				continue
			}
			if undo := e.deleteText(id); undo != nil {
				err = errors.Join(err, fmt.Errorf("undo text for %d: %w", id, undo))
			}
		}
		// Other shards may already have completed. Exclude every inserted row
		// before making the table available for queries or a subsequent flush.
		for i, row := range rows {
			if key, ok := active.GetID(ctx, uint32(row)); ok && key == ids[i] {
				e.markDeleted(active.ID(), uint32(row))
			}
		}
		return nil, err
	}
	for i, id := range ids {
		e.pkIndex.Upsert(id, model.Location{SegmentID: active.ID(), RowID: rows[i]})
	}
	return ids, nil
}

// Delete is idempotent. Commit publishes the deletion.
func (e *Engine) Delete(ctx context.Context, id model.ID) (err error) {
	start := time.Now()
	defer func() { e.metrics.OnDelete(time.Since(start), err) }()
	_, err = e.BatchDelete(ctx, []model.ID{id})
	return err
}

// BatchDelete counts completed requests, including missing and repeated IDs.
func (e *Engine) BatchDelete(ctx context.Context, ids []model.ID) (int, error) {
	if err := e.writable(ctx); err != nil {
		return 0, err
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if err := e.writable(ctx); err != nil {
		return 0, err
	}
	if e.lexicalIndex != nil {
		ids = slices.Clone(ids)
	}
	for i, id := range ids {
		if err := ctx.Err(); err != nil {
			return i, err
		}
		if err := e.deleteLocked(id); err != nil {
			return i, fmt.Errorf("delete %d: %w", i, err)
		}
	}
	return len(ids), nil
}

func (e *Engine) deleteLocked(id model.ID) error {
	loc, exists := e.pkIndex.Get(id)
	if !exists {
		return nil
	}
	if !e.canEdit() {
		return ErrIDExhausted
	}
	if e.lexicalIndex != nil {
		if err := e.deleteText(id); err != nil {
			return err
		}
	}
	e.lsn.Add(1)
	e.retire(id, loc)
	return nil
}

func (e *Engine) retire(id model.ID, loc model.Location) {
	e.markDeleted(loc.SegmentID, uint32(loc.RowID))
	e.pkIndex.Delete(id)
	e.dirtyDeletes = true
}
