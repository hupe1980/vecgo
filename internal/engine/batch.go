package engine

import (
	"context"
	"fmt"

	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
)

// OpType represents the type of operation in a batch.
type OpType uint8

const (
	OpInsert OpType = iota
	OpDelete
)

// BatchOp represents a single operation in a WriteBatch.
type BatchOp struct {
	Type OpType
	// ID is used for Delete. Ignored for Insert (auto-generated).
	ID       model.ID
	Vector   []float32
	Metadata metadata.Document
	Payload  []byte
}

// WriteBatch accumulates a batch of operations to be executed in order.
// It is not thread-safe and should be used by a single goroutine.
type WriteBatch struct {
	ops []BatchOp
}

// NewWriteBatch creates a new empty WriteBatch.
func NewWriteBatch() *WriteBatch {
	return &WriteBatch{}
}

// AddInsert adds an insert operation to the batch.
func (b *WriteBatch) AddInsert(vector []float32, md metadata.Document, payload []byte) {
	b.ops = append(b.ops, BatchOp{
		Type:     OpInsert,
		Vector:   vector,
		Metadata: md,
		Payload:  payload,
	})
}

// AddDelete adds a delete operation to the batch.
func (b *WriteBatch) AddDelete(id model.ID) {
	b.ops = append(b.ops, BatchOp{
		Type: OpDelete,
		ID:   id,
	})
}

// Len returns the number of operations in the batch.
func (b *WriteBatch) Len() int {
	return len(b.ops)
}

// Clear resets the batch for reuse.
func (b *WriteBatch) Clear() {
	clear(b.ops)
	b.ops = b.ops[:0]
}

// ApplyBatch executes a batch of operations in order. A runtime error may leave a prefix applied.
// It returns the IDs of inserted records (0 for non-inserts) and any error.
func (e *Engine) ApplyBatch(ctx context.Context, batch *WriteBatch) ([]model.ID, error) {
	if err := e.writable(ctx); err != nil {
		return nil, err
	}
	if batch == nil {
		return nil, ErrInvalidArgument
	}
	n := batch.Len()
	if n == 0 {
		return nil, nil
	}

	for i, op := range batch.ops {
		if op.Type == OpInsert {
			if err := e.validateRecord(op.Vector, op.Metadata); err != nil {
				return nil, fmt.Errorf("op %d: %w", i, err)
			}
		}
	}
	e.mu.Lock()
	defer e.finishWrite()
	if err := e.writable(ctx); err != nil {
		return nil, err
	}
	ids := make([]model.ID, n)
	for i, op := range batch.ops {
		if err := ctx.Err(); err != nil {
			return ids, err
		}
		var err error
		if op.Type == OpInsert {
			ids[i], err = e.insertLocked(ctx, op.Vector, op.Metadata, op.Payload)
		} else {
			err = e.deleteLocked(op.ID)
		}
		if err != nil {
			return ids, fmt.Errorf("op %d: %w", i, err)
		}
	}
	return ids, nil
}
