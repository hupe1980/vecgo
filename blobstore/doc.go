// Package blobstore provides concurrent storage for Vecgo.
//
// NewLocalStore uses local files. NewMemoryStore supports tests. The s3 and
// minio subpackages provide remote adapters with range reads and streaming
// uploads. Each database needs a dedicated directory or prefix and one writer.
//
// Implementations must replace objects atomically, make new writes visible
// immediately, and provide complete prefix listings for safe reclamation.
// Missing objects must satisfy errors.Is(err, ErrNotFound).
package blobstore
