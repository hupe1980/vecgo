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
	"github.com/hupe1980/vecgo/internal/streamio"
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
		if page.IsTruncated == nil || len(page.CommonPrefixes) != 0 ||
			(page.KeyCount != nil && int(*page.KeyCount) != len(page.Contents)) ||
			(!*page.IsTruncated && aws.ToString(page.NextContinuationToken) != "") {
			return nil, errors.New("s3: incomplete listing, inconsistent page metadata")
		}
		if *page.IsTruncated {
			token := aws.ToString(page.NextContinuationToken)
			if token == "" || seen[token] {
				return nil, errors.New("s3: incomplete listing, missing or repeated continuation token")
			}
			seen[token] = true
		}
		for _, obj := range page.Contents {
			if aws.ToString(obj.Key) == "" || !strings.HasPrefix(*obj.Key, fullPrefix) {
				return nil, errors.New("s3: incomplete listing, missing or unexpected object key")
			}
			name, ok := strings.CutPrefix(aws.ToString(obj.Key), s.prefix)
			if ok && name != "" && strings.HasPrefix(name, prefix) {
				keys = append(keys, name)
			}
		}
	}
	sort.Strings(keys)
	for i := 1; i < len(keys); i++ {
		if keys[i] == keys[i-1] {
			return nil, errors.New("s3: incomplete listing, duplicate object key")
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return keys, nil
}

func missingObject(err error) bool {
	var nf *types.NotFound
	var nsk *types.NoSuchKey
	return errors.As(err, &nf) || errors.As(err, &nsk)
}

func openBlob(ctx context.Context, client Client, bucket, key string) (blobstore.Blob, error) {
	head, err := client.HeadObject(ctx, &s3.HeadObjectInput{
		Bucket: aws.String(bucket),
		Key:    aws.String(key),
	})
	if err != nil {
		if streamio.Only(err, missingObject) {
			return nil, blobstore.ErrNotFound
		}
		return nil, err
	}

	if head.ContentLength == nil || *head.ContentLength < 0 {
		return nil, fmt.Errorf("missing or invalid size for %q", key)
	}
	id := remote.Identity{ETag: aws.ToString(head.ETag), Version: aws.ToString(head.VersionId)}
	return &remote.Blob{Length: *head.ContentLength, Fetch: func(ctx context.Context, start, end int64) (io.ReadCloser, error) {
		req := &s3.GetObjectInput{
			Bucket: aws.String(bucket), Key: aws.String(key), Range: aws.String(fmt.Sprintf("bytes=%d-%d", start, end)),
		}
		if id.ETag != "" {
			req.IfMatch = aws.String(id.ETag)
		}
		resp, err := client.GetObject(ctx, req)
		if err != nil {
			return nil, err
		}
		length := int64(-1)
		if resp.ContentLength != nil {
			length = *resp.ContentLength
		}
		actual := remote.Identity{ETag: aws.ToString(resp.ETag), Version: aws.ToString(resp.VersionId)}
		return id.CheckRange(resp.Body, actual, aws.ToString(resp.ContentRange), length, start, end, *head.ContentLength)
	}}, nil
}
