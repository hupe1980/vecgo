package lexical

import (
	"context"

	"github.com/hupe1980/vecgo/model"
)

// Index supplies a keyword ranking for one database handle. Provide a fresh
// instance for each open. Vecgo closes it after use or a failed rebuild.
// Search may run concurrently. Callbacks run inside a database operation and
// must not call back into the same DB or retain an eligibility callback.
type Index interface {
	// Add adds a document to the index.
	Add(id model.ID, text string) error
	// Delete removes a document. It must succeed for missing IDs, including
	// records without text and cleanup after a failed Add.
	Delete(id model.ID) error
	// Search performs a keyword search and returns a list of candidates.
	// The context can be used for cancellation.
	Search(ctx context.Context, text string, k int) ([]model.Candidate, error)
	// Close closes the index.
	Close() error
}
