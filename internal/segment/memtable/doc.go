// Package memtable implements the active, in-memory segment.
//
// Each of 16 shards allocates its HNSW graph on first use. The high four
// bits of a physical row identify the shard. The remaining bits address
// the vector, external ID, interned metadata and payload within that shard.
//
// Search shares one bounded heap across shards. Deferred writes, metadata
// predicates and row exclusions use full-vector scans. Callers can also
// request scans for small tables or to establish exact reference results.
// Filter keys are interned once per query. Missing fields fail a predicate.
//
// Published segments can have a different physical layout. Use the record
// ID for stable identity across flushes and compactions.
package memtable
