package vecgo

import (
	"slices"

	"github.com/hupe1980/vecgo/internal/engine"
	"github.com/hupe1980/vecgo/metadata"
)

// RecordBuilder collects a vector and optional fields until Build.
type RecordBuilder struct {
	rec Record
}

// NewRecord creates a new RecordBuilder with the given vector.
func NewRecord(vector []float32) *RecordBuilder {
	return &RecordBuilder{rec: Record{Vector: vector}}
}

// WithMetadata adds a metadata field to the record.
func (b *RecordBuilder) WithMetadata(key string, value metadata.Value) *RecordBuilder {
	if b.rec.Metadata == nil {
		b.rec.Metadata = make(metadata.Document)
	}
	b.rec.Metadata[key] = value
	return b
}

// WithPayload sets the payload (arbitrary bytes, typically JSON).
func (b *RecordBuilder) WithPayload(payload []byte) *RecordBuilder {
	b.rec.Payload = payload
	return b
}

// Build snapshots the vector, metadata and payload. The builder can be reused.
func (b *RecordBuilder) Build() Record {
	return Record{Vector: slices.Clone(b.rec.Vector), Metadata: b.rec.Metadata.Clone(), Payload: slices.Clone(b.rec.Payload)}
}

// WriteBatch accumulates a batch of operations to be executed in order.
// It is not thread-safe and should be used by a single goroutine.
type WriteBatch struct {
	ops []engine.BatchOp
}

// NewWriteBatch creates a new empty WriteBatch.
func NewWriteBatch() *WriteBatch {
	return &WriteBatch{}
}

// AddInsert snapshots the vector, metadata and payload for a later ApplyBatch.
func (b *WriteBatch) AddInsert(vector []float32, md metadata.Document, payload []byte) {
	b.ops = append(b.ops, engine.BatchOp{
		Type:     engine.OpInsert,
		Vector:   slices.Clone(vector),
		Metadata: md.Clone(),
		Payload:  slices.Clone(payload),
	})
}

// AddDelete adds a delete operation to the batch.
func (b *WriteBatch) AddDelete(id ID) {
	b.ops = append(b.ops, engine.BatchOp{
		Type: engine.OpDelete,
		ID:   id,
	})
}

// Len returns the number of operations in the batch.
func (b *WriteBatch) Len() int {
	return len(b.ops)
}

// DiscardPrefix removes the first n operations. After ApplyBatch returns
// ids and an error, DiscardPrefix(len(ids)) keeps just the unfinished work.
// Invalid lengths leave the batch unchanged.
func (b *WriteBatch) DiscardPrefix(n int) error {
	if n < 0 || n > len(b.ops) {
		return ErrInvalidArgument
	}
	if n == len(b.ops) {
		b.Clear()
		return nil
	}
	clear(b.ops[:n])
	b.ops = b.ops[n:]
	return nil
}

// Clear drops the queued operations for reuse. It neither undoes applied
// writes nor securely wipes the buffers that held their data.
func (b *WriteBatch) Clear() {
	clear(b.ops)
	b.ops = b.ops[:0]
}
