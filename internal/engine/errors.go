package engine

import (
	"errors"

	"github.com/hupe1980/vecgo/internal/manifest"
	"github.com/hupe1980/vecgo/internal/resource"
	"github.com/hupe1980/vecgo/internal/segment"
)

var (
	ErrPublicationUnknown = manifest.ErrPublicationUnknown
	ErrLexicalUnavailable = errors.New("lexical index unavailable, reopen with a fresh index")
	// ErrClosed is returned when an operation is attempted on a closed engine or segment.
	ErrClosed = errors.New("engine closed")

	// ErrInvalidArgument is returned when an argument is invalid (e.g. wrong dimension, k <= 0).
	ErrInvalidArgument = errors.New("invalid argument")

	// ErrCorrupt is returned when data corruption is detected (checksum mismatch, etc.).
	ErrCorrupt = segment.ErrCorrupt

	// ErrIncompatibleFormat is returned when the on-disk format is not supported.
	ErrIncompatibleFormat = manifest.ErrIncompatibleFormat

	// ErrBackpressure is returned when the system is under heavy load and rejects the operation.
	ErrBackpressure = resource.ErrMemoryLimitExceeded

	// ErrIDExhausted means a record, segment, publication or sequence number would wrap.
	ErrIDExhausted = errors.New("ID range exhausted")

	// ErrNotFound is returned when a requested ID is not found.
	ErrNotFound = errors.New("not found")

	// ErrReadOnly is returned when a write operation is attempted on a read-only engine.
	// Use ReadOnly() option for stateless serverless deployments.
	ErrReadOnly = errors.New("engine is read-only")
)
