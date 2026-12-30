// Package diskann stores immutable graph segments for approximate L2 search.
//
// The writer permutes rows for graph locality. IDs, full vectors, metadata,
// quantization codes and payloads use the final physical order. Optional
// codes support approximate scoring. The full vectors remain available
// for reranking, exhaustive retrieval and subsequent compaction.
//
// See FileHeader for layout and Version for the format accepted by Open.
package diskann
