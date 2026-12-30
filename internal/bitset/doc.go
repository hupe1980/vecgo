// Package bitset tracks deleted HNSW nodes by dense, shard-local ordinal.
// Each block covers 65,536 nodes in 8 KiB. Growing the directory leaves
// existing blocks in place for concurrent readers and writers.
package bitset
