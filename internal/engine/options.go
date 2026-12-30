package engine

import (
	"slices"

	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
)

func combineFilters(a, b *metadata.FilterSet) *metadata.FilterSet {
	if a == nil {
		return b
	}
	if b == nil {
		return a
	}
	return metadata.NewFilterSet(slices.Concat(a.Filters, b.Filters)...)
}

// WithFilter adds predicates to the search conjunction.
func WithFilter(filter *metadata.FilterSet) func(*model.SearchOptions) {
	return func(opts *model.SearchOptions) {
		opts.Filter = combineFilters(opts.Filter, filter)
	}
}

// WithRefineFactor sets the refine factor for the search.
func WithRefineFactor(factor float32) func(*model.SearchOptions) {
	return func(opts *model.SearchOptions) {
		opts.RefineFactor = factor
	}
}

// WithNProbes sets the number of probes for the search.
func WithNProbes(n int) func(*model.SearchOptions) {
	return func(opts *model.SearchOptions) {
		opts.NProbes = n
	}
}

// WithVector requests the vector to be returned in the search results.
func WithVector() func(*model.SearchOptions) {
	return func(opts *model.SearchOptions) {
		opts.IncludeVector = true
	}
}

// WithMetadata requests the metadata to be returned in the search results.
func WithMetadata() func(*model.SearchOptions) {
	return func(opts *model.SearchOptions) {
		opts.IncludeMetadata = true
	}
}

// WithPayload requests the payload to be returned in the search results.
func WithPayload() func(*model.SearchOptions) {
	return func(opts *model.SearchOptions) {
		opts.IncludePayload = true
	}
}
