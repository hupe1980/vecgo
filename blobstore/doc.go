// Package blobstore provides concurrent storage for Vecgo.
//
// NewLocalStore uses local files. NewMemoryStore supports tests. The s3 and
// minio subpackages provide remote adapters with range reads and streaming
// uploads. Each database needs a dedicated directory or prefix and one writer.
//
// Implementations must replace objects atomically, make new writes visible
// immediately, and provide complete prefix listings for safe reclamation.
// Keep published objects immutable while readers use them. A cached blob
// shares blocks only within the same open, including concurrent partial reads.
// Signal a missing object with ErrNotFound at Open. Propagate read and
// close failures even if all expected bytes arrived.
package blobstore
