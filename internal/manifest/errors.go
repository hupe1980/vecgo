package manifest

import "errors"

var (
	// ErrPublicationUnknown means CURRENT may have changed despite a failed write.
	ErrPublicationUnknown = errors.New("publication outcome unknown, reopen the database")
	ErrIncompatibleFormat = errors.New("incompatible format")
	// ErrNotFound is returned when the manifest file does not exist.
	ErrNotFound = errors.New("manifest not found")

	// ErrInvalidManifest is returned when the manifest content is invalid.
	ErrInvalidManifest = errors.New("invalid manifest")
)
