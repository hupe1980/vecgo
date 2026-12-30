// Package hnsw implements hierarchical graph search for active vectors.
// Deferred inserts store vectors without graph links. The active table
// scans all eligible vectors when it contains deferred rows.
package hnsw
