package s3

import (
	"bytes"
	"context"
	"errors"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/s3"
	"github.com/aws/smithy-go"
)

// ErrConflict is returned when a conditional write fails due to the object already existing.
var ErrConflict = errors.New("object already exists")

// ExpressStore supports conditional creation on S3 Express directory buckets.
type ExpressStore struct{ *Store }

// NewExpressStore configures a directory bucket.
func NewExpressStore(client Client, bucket, rootPrefix string, opts ...StoreOption) *ExpressStore {
	return &ExpressStore{NewStore(client, bucket, rootPrefix, opts...)}
}

// List requests a directory prefix, then matches partial filenames locally.
// S3 Express requires a trailing slash for non-empty request prefixes.
func (s *ExpressStore) List(ctx context.Context, prefix string) ([]string, error) {
	return s.list(ctx, s.prefix, prefix)
}

// PutIfNotExists writes a blob only if it doesn't already exist.
// Uses S3 Express conditional writes for atomic create operations.
// Returns ErrConflict if the key already exists.
func (s *ExpressStore) PutIfNotExists(ctx context.Context, name string, data []byte) error {
	key := s.key(name)

	input := &s3.PutObjectInput{
		Bucket:        aws.String(s.bucket),
		Key:           aws.String(key),
		Body:          bytes.NewReader(data),
		ContentLength: aws.Int64(int64(len(data))),
		IfNoneMatch:   aws.String("*"), // Only succeed if object doesn't exist
	}

	if s.config.EnableChecksum {
		input.ChecksumCRC32C = aws.String(computeCRC32C(data))
	}

	_, err := s.client.PutObject(ctx, input)
	if err != nil {
		// Check for precondition failed (object already exists)
		// S3 Express returns PreconditionFailed or ConditionalRequestConflict
		var apiErr smithy.APIError
		if errors.As(err, &apiErr) {
			code := apiErr.ErrorCode()
			if code == "PreconditionFailed" || code == "ConditionalRequestConflict" {
				return ErrConflict
			}
		}
		return err
	}
	return nil
}
