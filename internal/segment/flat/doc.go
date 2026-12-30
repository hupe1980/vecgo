// Package flat stores immutable full vectors and their associated records.
//
// Compaction can partition the vectors or add quantization codes. Full
// vectors remain available for exact scoring. An optional in-memory scalar
// index limits document evaluation for equality, scalar membership and ranges.
// The index is built from the stored documents in physical row order.
package flat
