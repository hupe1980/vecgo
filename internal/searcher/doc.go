// Package searcher provides heaps, visited sets, counters and pooled buffers
// for one vector query. A caller owns its Searcher until Put releases it.
// Any result data that outlives the search must be independent of that pool.
package searcher
