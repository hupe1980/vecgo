package s3

import (
	"context"
	"errors"
	"fmt"
	"io"
	"sort"
	"strings"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/s3"
	"github.com/aws/aws-sdk-go-v2/service/s3/types"
	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/blobstore/internal/remote"
)

func (s *Store) list(ctx context.Context, fullPrefix, prefix string) ([]string, error) {
	var keys []string
	seen := make(map[string]bool)
	paginator := s3.NewListObjectsV2Paginator(s.client, &s3.ListObjectsV2Input{
		Bucket: aws.String(s.bucket), Prefix: aws.String(fullPrefix),
	})
	for paginator.HasMorePages() {
		page, err := paginator.NextPage(ctx)
		if err != nil {
			return nil, err
		}
		if aws.ToBool(page.IsTruncated) {
			token := aws.ToString(page.NextContinuationToken)
			if token == "" || seen[token] {
				return nil, errors.New("s3: incomplete listing, missing or repeated continuation token")
			}
			seen[token] = true
		}
		for _, obj := range page.Contents {
			if obj.Key == nil {
				return nil, errors.New("s3: incomplete listing, missing object key")
			}
			name, ok := strings.CutPrefix(aws.ToString(obj.Key), s.prefix)
			if ok && name != "" && strings.HasPrefix(name, prefix) {
				keys = append(keys, name)
			}
		}
	}
	sort.Strings(keys)
	return keys, nil
}

// openBlob is a shared helper for opening S3 blobs.
func openBlob(ctx context.Context, client Client, bucket, key string) (blobstore.Blob, error) {
	head, err := client.HeadObject(ctx, &s3.HeadObjectInput{
		Bucket: aws.String(bucket),
		Key:    aws.String(key),
	})
	if err != nil {
		var nf *types.NotFound
		if errors.As(err, &nf) {
			return nil, blobstore.ErrNotFound
		}
		var nsk *types.NoSuchKey
		if errors.As(err, &nsk) {
			return nil, blobstore.ErrNotFound
		}
		return nil, err
	}

	if head.ContentLength == nil || *head.ContentLength < 0 {
		return nil, fmt.Errorf("missing or invalid size for %q", key)
	}
	return &remote.Blob{Length: *head.ContentLength, Fetch: func(ctx context.Context, start, end int64) (io.ReadCloser, error) {
		resp, err := client.GetObject(ctx, &s3.GetObjectInput{
			Bucket: aws.String(bucket), Key: aws.String(key), Range: aws.String(fmt.Sprintf("bytes=%d-%d", start, end)),
		})
		if err != nil {
			return nil, err
		}
		return resp.Body, nil
	}}, nil
}
