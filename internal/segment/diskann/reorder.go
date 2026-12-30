package diskann

import (
	"context"

	"github.com/hupe1980/vecgo/model"
)

// reorderBFS reorders the graph and all associated data in BFS order
// to improve cache locality during search.
func (w *Writer) reorderBFS(ctx context.Context) error {
	n := len(w.vectors)
	if n == 0 {
		return nil
	}

	// The BFS queue is itself the new row order. Start a new traversal
	// at each disconnected component so every original row is preserved.
	perm := make([]uint32, 0, n)
	invPerm := make([]uint32, n)
	for i := range invPerm {
		invPerm[i] = ^uint32(0)
	}
	enqueue := func(id uint32) {
		if invPerm[id] == ^uint32(0) {
			invPerm[id] = uint32(len(perm))
			perm = append(perm, id)
		}
	}
	enqueue(w.entryPoint)
	for head, seed := 0, 0; head < n; head++ {
		if head&255 == 0 && ctx.Err() != nil {
			return ctx.Err()
		}
		if head == len(perm) {
			for invPerm[seed] != ^uint32(0) {
				seed++
			}
			enqueue(uint32(seed))
		}
		for _, id := range w.graph[perm[head]] {
			enqueue(id)
		}
	}

	newVectors := make([][]float32, n)
	newIds := make([]model.ID, n)
	newMetadata := make([][]byte, n)
	newPayloads := make([][]byte, n)
	newGraph := make([][]uint32, n)

	var newCompressedVectors [][]byte
	if len(w.compressedVectors) > 0 {
		newCompressedVectors = make([][]byte, n)
	}

	for newID, oldID := range perm {
		newVectors[newID] = w.vectors[oldID]
		newIds[newID] = w.ids[oldID]
		newMetadata[newID] = w.metadata[oldID]
		newPayloads[newID] = w.payloads[oldID]

		edges := w.graph[oldID]
		for i, neighbor := range edges {
			edges[i] = invPerm[neighbor]
		}
		newGraph[newID] = edges

		if newCompressedVectors != nil {
			newCompressedVectors[newID] = w.compressedVectors[oldID]
		}
	}

	w.vectors = newVectors
	w.ids = newIds
	w.metadata = newMetadata
	w.payloads = newPayloads
	w.graph = newGraph
	w.compressedVectors = newCompressedVectors

	w.entryPoint = invPerm[w.entryPoint]

	return nil
}
