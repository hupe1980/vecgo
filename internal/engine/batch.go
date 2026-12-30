package engine

import (
	"context"
	"fmt"
	"slices"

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

// ApplyBatch executes a batch of operations in order. A runtime error may leave a prefix applied.
// Each completed operation contributes one slot, zero for a deletion.
func (e *Engine) ApplyBatch(ctx context.Context, ops []BatchOp) ([]model.ID, error) {
	if err := e.writable(ctx); err != nil {
		return nil, err
	}
	n := len(ops)
	if n == 0 {
		return nil, nil
	}

	for i, op := range ops {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		switch op.Type {
		case OpDelete:
			continue
		case OpInsert:
			if err := e.validateRecord(op.Vector, op.Metadata); err != nil {
				return nil, fmt.Errorf("op %d: %w", i, err)
			}
		default:
			return nil, fmt.Errorf("op %d: %w: unknown operation %d", i, ErrInvalidArgument, op.Type)
		}
	}
	e.mu.Lock()
	defer e.finishWrite()
	if err := e.writable(ctx); err != nil {
		return nil, err
	}
	// A lexical callback may clear or refill the submitted WriteBatch.
	if e.lexicalIndex != nil {
		ops = slices.Clone(ops)
	}
	ids := make([]model.ID, n)
	for i, op := range ops {
		if err := ctx.Err(); err != nil {
			return ids[:i:i], err
		}
		var err error
		if op.Type == OpInsert {
			ids[i], err = e.insertLocked(ctx, op.Vector, op.Metadata, op.Payload, 0)
		} else {
			err = e.deleteLocked(op.ID)
		}
		if err != nil {
			return ids[:i:i], fmt.Errorf("op %d: %w", i, err)
		}
	}
	return ids, nil
}
