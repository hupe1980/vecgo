package minio

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"sort"
	"strings"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/blobstore/internal/remote"
	"github.com/minio/minio-go/v7"
)

// Store implements blobstore.BlobStore for MinIO and S3-compatible storage.
type Store struct {
	client *minio.Client
	bucket string
	prefix string
}

// NewStore creates a new MinIO blob store.
// bucket is the MinIO bucket name.
// rootPrefix is prepended to all keys (e.g. "vectors/").
func NewStore(client *minio.Client, bucket, rootPrefix string) *Store {
	return &Store{
		client: client,
		bucket: bucket,
		prefix: remote.Prefix(rootPrefix),
	}
}

func (s *Store) key(name string) string {
	return s.prefix + name
}

// Open opens an existing blob for reading.
func (s *Store) Open(ctx context.Context, name string) (blobstore.Blob, error) {
	key := s.key(name)

	info, err := s.client.StatObject(ctx, s.bucket, key, minio.StatObjectOptions{})
	if err != nil {
		errResp := minio.ToErrorResponse(err)
		if errResp.Code == "NoSuchKey" || errResp.Code == "NotFound" {
			return nil, blobstore.ErrNotFound
		}
		return nil, err
	}

	if info.Size < 0 {
		return nil, fmt.Errorf("invalid object size for %q", key)
	}
	id := remote.Identity{ETag: info.ETag, Version: info.VersionID}
	return &remote.Blob{Length: info.Size, Fetch: func(ctx context.Context, start, end int64) (io.ReadCloser, error) {
		opts := minio.GetObjectOptions{}
		if id.ETag != "" {
			if err := opts.SetMatchETag(id.ETag); err != nil {
				return nil, err
			}
		}
		if err := opts.SetRange(start, end); err != nil {
			return nil, err
		}
		// Core exposes the response headers and the underlying stream.
		body, part, header, err := (minio.Core{Client: s.client}).GetObject(ctx, s.bucket, key, opts)
		if err != nil {
			return nil, err
		}
		actual := remote.Identity{ETag: part.ETag, Version: part.VersionID}
		return id.CheckRange(body, actual, header.Get("Content-Range"), part.Size, start, end, info.Size)
	}}, nil
}

// Put writes a blob atomically.
func (s *Store) Put(ctx context.Context, name string, data []byte) error {
	key := s.key(name)
	_, err := s.client.PutObject(ctx, s.bucket, key, bytes.NewReader(data), int64(len(data)), minio.PutObjectOptions{})
	return err
}

// Create creates a new blob for streaming writes.
func (s *Store) Create(ctx context.Context, name string) (blobstore.WritableBlob, error) {
	key := s.key(name)
	return remote.Upload(ctx, func(r io.Reader) error {
		_, err := s.client.PutObject(ctx, s.bucket, key, r, -1, minio.PutObjectOptions{})
		return err
	})
}

// Delete removes a blob.
func (s *Store) Delete(ctx context.Context, name string) error {
	key := s.key(name)
	err := s.client.RemoveObject(ctx, s.bucket, key, minio.RemoveObjectOptions{})
	if err != nil {
		errResp := minio.ToErrorResponse(err)
		if errResp.Code == "NoSuchKey" || errResp.Code == "NotFound" {
			return nil // Already gone
		}
		return err
	}
	return nil
}

// List returns all blob names with the given prefix.
func (s *Store) List(ctx context.Context, prefix string) ([]string, error) {
	fullPrefix := s.key(prefix)

	var names []string
	seen := make(map[string]bool)
	for obj := range s.client.ListObjectsIter(ctx, s.bucket, minio.ListObjectsOptions{
		Prefix:    fullPrefix,
		Recursive: true, FetchOwner: new(false),
	}) {
		if obj.Err != nil {
			return nil, obj.Err
		}
		if obj.Key == "" || !strings.HasPrefix(obj.Key, fullPrefix) || seen[obj.Key] {
			return nil, errors.New("minio: incomplete listing, missing, unexpected or duplicate object key")
		}
		seen[obj.Key] = true
		if name := strings.TrimPrefix(obj.Key, s.prefix); name != "" {
			names = append(names, name)
		}
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}
	sort.Strings(names)
	return names, nil
}
