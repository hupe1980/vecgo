package lexical

import (
	"context"

	"github.com/hupe1980/vecgo/model"
)

// Index supplies a keyword ranking for one database handle. Provide a fresh
// instance for each open. Once options pass validation, Vecgo closes the
// index when initialization fails or when the handle closes.
// Search may run concurrently. Callbacks run inside a database operation and
// must not call back into the same DB or retain an eligibility callback.
type Index interface {
	// Add adds a document to the index.
	Add(id model.ID, text string) error
	// Delete removes a document. It must succeed for missing IDs, including
	// records without text and cleanup after a failed Add.
	Delete(id model.ID) error
	// Search returns up to k unique IDs in rank order with finite scores.
	// Vecgo ignores all other fields. Honor context cancellation.
	Search(ctx context.Context, text string, k int) ([]model.Candidate, error)
	// Close closes the index.
	Close() error
}

// FilteredIndex can exclude ineligible IDs before the top-k cutoff.
// Call accept synchronously during SearchFiltered and propagate errors.
// Without this method a filtered query requests the full keyword ranking.
type FilteredIndex interface {
	Index
	SearchFiltered(ctx context.Context, text string, k int, accept func(model.ID) (bool, error)) ([]model.Candidate, error)
}
