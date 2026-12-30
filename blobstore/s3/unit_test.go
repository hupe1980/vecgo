package s3

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/s3"
	"github.com/aws/aws-sdk-go-v2/service/s3/types"
	"github.com/aws/smithy-go"
	"github.com/hupe1980/vecgo/blobstore"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
)

func TestStore_Open(t *testing.T) {
	mockClient := new(MockS3Client)
	store := NewStore(mockClient, "test-bucket", "prefix")

	t.Run("NotFound", func(t *testing.T) {
		mockClient.On("HeadObject", mock.Anything, mock.MatchedBy(func(input *s3.HeadObjectInput) bool {
			return *input.Bucket == "test-bucket" && *input.Key == "prefix/foo"
		})).Return(nil, &types.NotFound{}).Once()

		_, err := store.Open(context.Background(), "foo")
		assert.Equal(t, blobstore.ErrNotFound, err)
	})

	t.Run("Success", func(t *testing.T) {
		mockClient.On("HeadObject", mock.Anything, mock.MatchedBy(func(input *s3.HeadObjectInput) bool {
			return *input.Bucket == "test-bucket" && *input.Key == "prefix/bar"
		})).Return(&s3.HeadObjectOutput{
			ContentLength: aws.Int64(100),
		}, nil).Once()

		blob, err := store.Open(context.Background(), "bar")
		assert.NoError(t, err)
		assert.Equal(t, int64(100), blob.Size())
	})
}

func TestStore_Delete(t *testing.T) {
	mockClient := new(MockS3Client)
	store := NewStore(mockClient, "test-bucket", "prefix")

	mockClient.On("DeleteObject", mock.Anything, mock.MatchedBy(func(input *s3.DeleteObjectInput) bool {
		return *input.Bucket == "test-bucket" && *input.Key == "prefix/del"
	})).Return(&s3.DeleteObjectOutput{}, nil).Once()

	err := store.Delete(context.Background(), "del")
	assert.NoError(t, err)
}

func TestStore_List(t *testing.T) {
	mockClient := new(MockS3Client)
	store := NewStore(mockClient, "test-bucket", "prefix/")

	mockClient.On("ListObjectsV2", mock.Anything, mock.MatchedBy(func(input *s3.ListObjectsV2Input) bool {
		return *input.Bucket == "test-bucket" && *input.Prefix == "prefix/"
	})).Return(&s3.ListObjectsV2Output{
		IsTruncated: aws.Bool(false),
		Contents: []types.Object{
			{Key: aws.String("prefix/file1")},
			{Key: aws.String("prefix/dir/file2")},
		},
	}, nil).Once()

	keys, err := store.List(context.Background(), "")
	assert.NoError(t, err)
	assert.Equal(t, []string{"dir/file2", "file1"}, keys)
}

func TestStore_List_Pagination(t *testing.T) {
	mockClient := new(MockS3Client)
	store := NewStore(mockClient, "test-bucket", "prefix/")

	// Page 1
	mockClient.On("ListObjectsV2", mock.Anything, mock.MatchedBy(func(input *s3.ListObjectsV2Input) bool {
		return input.ContinuationToken == nil
	})).Return(&s3.ListObjectsV2Output{
		IsTruncated:           aws.Bool(true),
		NextContinuationToken: aws.String("token"),
		Contents:              []types.Object{{Key: aws.String("prefix/1")}},
	}, nil).Once()

	// Page 2
	mockClient.On("ListObjectsV2", mock.Anything, mock.MatchedBy(func(input *s3.ListObjectsV2Input) bool {
		return input.ContinuationToken != nil && *input.ContinuationToken == "token"
	})).Return(&s3.ListObjectsV2Output{
		IsTruncated: aws.Bool(false),
		Contents:    []types.Object{{Key: aws.String("prefix/2")}},
	}, nil).Once()

	keys, err := store.List(context.Background(), "")
	assert.NoError(t, err)
	assert.Equal(t, []string{"1", "2"}, keys)
}

func TestBlob_ReadAt(t *testing.T) {
	mockClient := new(MockS3Client)
	mockClient.On("HeadObject", mock.Anything, mock.Anything).Return(&s3.HeadObjectOutput{ContentLength: aws.Int64(10)}, nil).Once()
	blob, openErr := NewStore(mockClient, "b", "").Open(t.Context(), "k")
	if openErr != nil {
		t.Fatal(openErr)
	}

	mockClient.On("GetObject", mock.Anything, mock.MatchedBy(func(input *s3.GetObjectInput) bool {
		return *input.Bucket == "b" && *input.Key == "k" && *input.Range == "bytes=0-4"
	})).Return(&s3.GetObjectOutput{
		ContentRange: aws.String("bytes 0-4/10"), Body: io.NopCloser(strings.NewReader("hello")),
	}, nil).Once()

	ctx := context.Background()
	buf := make([]byte, 5)
	n, err := blob.ReadAt(ctx, buf, 0)
	assert.Equal(t, 5, n)
	assert.NoError(t, err)
	assert.Equal(t, "hello", string(buf))
}

func TestBlob_ReadRange(t *testing.T) {
	mockClient := new(MockS3Client)
	mockClient.On("HeadObject", mock.Anything, mock.Anything).Return(&s3.HeadObjectOutput{ContentLength: aws.Int64(10)}, nil).Once()
	blob, openErr := NewStore(mockClient, "b", "").Open(t.Context(), "k")
	if openErr != nil {
		t.Fatal(openErr)
	}

	mockClient.On("GetObject", mock.Anything, mock.MatchedBy(func(input *s3.GetObjectInput) bool {
		return *input.Bucket == "b" && *input.Key == "k" && *input.Range == "bytes=2-6"
	})).Return(&s3.GetObjectOutput{
		ContentRange: aws.String("bytes 2-6/10"), Body: io.NopCloser(strings.NewReader("llo W")),
	}, nil).Once()

	ctx := context.Background()
	r, err := blob.ReadRange(ctx, 2, 5)
	assert.NoError(t, err)
	defer r.Close()

	buf, err := io.ReadAll(r)
	assert.NoError(t, err)
	assert.Equal(t, "llo W", string(buf))
}

func TestStore_Create(t *testing.T) {
	mockClient := new(MockS3Client)
	store := NewStore(mockClient, "test-bucket", "prefix")

	mockClient.On("PutObject", mock.Anything, mock.MatchedBy(func(input *s3.PutObjectInput) bool {
		return *input.Bucket == "test-bucket" && *input.Key == "prefix/new"
	})).Run(func(args mock.Arguments) {
		input := args.Get(1).(*s3.PutObjectInput)
		// Consume body to let pipe finish
		io.ReadAll(input.Body)
	}).Return(&s3.PutObjectOutput{}, nil).Once()

	wb, err := store.Create(context.Background(), "new")
	assert.NoError(t, err)

	_, err = wb.Write([]byte("content"))
	assert.NoError(t, err)

	err = wb.Close()
	assert.NoError(t, err)
}

// ExpressStore tests

func TestExpressStore_Open(t *testing.T) {
	mockClient := new(MockS3Client)
	store := NewExpressStore(mockClient, "express-bucket--usw2-az1--x-s3", "data")

	t.Run("NotFound", func(t *testing.T) {
		mockClient.On("HeadObject", mock.Anything, mock.MatchedBy(func(input *s3.HeadObjectInput) bool {
			return *input.Bucket == "express-bucket--usw2-az1--x-s3" && *input.Key == "data/missing"
		})).Return(nil, &types.NotFound{}).Once()

		_, err := store.Open(context.Background(), "missing")
		assert.Equal(t, blobstore.ErrNotFound, err)
	})

	t.Run("Success", func(t *testing.T) {
		mockClient.On("HeadObject", mock.Anything, mock.MatchedBy(func(input *s3.HeadObjectInput) bool {
			return *input.Bucket == "express-bucket--usw2-az1--x-s3" && *input.Key == "data/segment.bin"
		})).Return(&s3.HeadObjectOutput{
			ContentLength: aws.Int64(4096),
		}, nil).Once()

		blob, err := store.Open(context.Background(), "segment.bin")
		assert.NoError(t, err)
		assert.Equal(t, int64(4096), blob.Size())
	})
}

func TestExpressStore_Put(t *testing.T) {
	mockClient := new(MockS3Client)
	store := NewExpressStore(mockClient, "express-bucket--usw2-az1--x-s3", "data")

	mockClient.On("PutObject", mock.Anything, mock.MatchedBy(func(input *s3.PutObjectInput) bool {
		return *input.Bucket == "express-bucket--usw2-az1--x-s3" &&
			*input.Key == "data/manifest.bin" &&
			input.IfNoneMatch == nil // Regular Put doesn't use conditional
	})).Run(func(args mock.Arguments) {
		input := args.Get(1).(*s3.PutObjectInput)
		data, _ := io.ReadAll(input.Body)
		assert.Equal(t, []byte("manifest-data"), data)
	}).Return(&s3.PutObjectOutput{}, nil).Once()

	err := store.Put(context.Background(), "manifest.bin", []byte("manifest-data"))
	assert.NoError(t, err)
}

func TestExpressStore_PutIfNotExists(t *testing.T) {
	t.Run("Success", func(t *testing.T) {
		mockClient := new(MockS3Client)
		store := NewExpressStore(mockClient, "express-bucket--usw2-az1--x-s3", "data")

		mockClient.On("PutObject", mock.Anything, mock.MatchedBy(func(input *s3.PutObjectInput) bool {
			return *input.Bucket == "express-bucket--usw2-az1--x-s3" &&
				*input.Key == "data/new-file.bin" &&
				input.IfNoneMatch != nil && *input.IfNoneMatch == "*"
		})).Return(&s3.PutObjectOutput{}, nil).Once()

		err := store.PutIfNotExists(context.Background(), "new-file.bin", []byte("data"))
		assert.NoError(t, err)
	})

	t.Run("Conflict_PreconditionFailed", func(t *testing.T) {
		mockClient := new(MockS3Client)
		store := NewExpressStore(mockClient, "express-bucket--usw2-az1--x-s3", "data")

		mockClient.On("PutObject", mock.Anything, mock.MatchedBy(func(input *s3.PutObjectInput) bool {
			return *input.Key == "data/existing.bin" &&
				input.IfNoneMatch != nil && *input.IfNoneMatch == "*"
		})).Return(nil, &mockAPIError{code: "PreconditionFailed"}).Once()

		err := store.PutIfNotExists(context.Background(), "existing.bin", []byte("data"))
		assert.Equal(t, ErrConflict, err)
	})

	t.Run("Conflict_ConditionalRequestConflict", func(t *testing.T) {
		mockClient := new(MockS3Client)
		store := NewExpressStore(mockClient, "express-bucket--usw2-az1--x-s3", "data")

		mockClient.On("PutObject", mock.Anything, mock.MatchedBy(func(input *s3.PutObjectInput) bool {
			return *input.Key == "data/existing2.bin" &&
				input.IfNoneMatch != nil && *input.IfNoneMatch == "*"
		})).Return(nil, &mockAPIError{code: "ConditionalRequestConflict"}).Once()

		err := store.PutIfNotExists(context.Background(), "existing2.bin", []byte("data"))
		assert.Equal(t, ErrConflict, err)
	})

	t.Run("OtherError", func(t *testing.T) {
		mockClient := new(MockS3Client)
		store := NewExpressStore(mockClient, "express-bucket--usw2-az1--x-s3", "data")

		mockClient.On("PutObject", mock.Anything, mock.Anything).
			Return(nil, errors.New("network error")).Once()

		err := store.PutIfNotExists(context.Background(), "file.bin", []byte("data"))
		assert.Error(t, err)
		assert.NotEqual(t, ErrConflict, err)
	})
}

// mockAPIError implements smithy.APIError for testing
type mockAPIError struct {
	code string
}

func (m *mockAPIError) Error() string { return m.code }

func (m *mockAPIError) ErrorCode() string { return m.code }

func (m *mockAPIError) ErrorMessage() string { return m.code }

func (m *mockAPIError) ErrorFault() smithy.ErrorFault { return smithy.FaultClient }

func TestExpressStore_Delete(t *testing.T) {
	mockClient := new(MockS3Client)
	store := NewExpressStore(mockClient, "express-bucket--usw2-az1--x-s3", "data")

	mockClient.On("DeleteObject", mock.Anything, mock.MatchedBy(func(input *s3.DeleteObjectInput) bool {
		return *input.Bucket == "express-bucket--usw2-az1--x-s3" && *input.Key == "data/old-segment"
	})).Return(&s3.DeleteObjectOutput{}, nil).Once()

	err := store.Delete(context.Background(), "old-segment")
	assert.NoError(t, err)
}

func TestExpressStore_List(t *testing.T) {
	mockClient := new(MockS3Client)
	store := NewExpressStore(mockClient, "express-bucket--usw2-az1--x-s3", "data/")

	mockClient.On("ListObjectsV2", mock.Anything, mock.MatchedBy(func(input *s3.ListObjectsV2Input) bool {
		return *input.Bucket == "express-bucket--usw2-az1--x-s3" && *input.Prefix == "data/"
	})).Return(&s3.ListObjectsV2Output{
		IsTruncated: aws.Bool(false),
		Contents: []types.Object{
			{Key: aws.String("data/segments/seg1.bin")},
			{Key: aws.String("data/segments/seg2.bin")},
			{Key: aws.String("data/other")},
		},
	}, nil).Once()

	keys, err := store.List(context.Background(), "segments")
	assert.NoError(t, err)
	assert.Equal(t, []string{"segments/seg1.bin", "segments/seg2.bin"}, keys)
}

func TestExpressStore_Create(t *testing.T) {
	mockClient := new(MockS3Client)
	store := NewExpressStore(mockClient, "express-bucket--usw2-az1--x-s3", "data")

	mockClient.On("PutObject", mock.Anything, mock.MatchedBy(func(input *s3.PutObjectInput) bool {
		return *input.Bucket == "express-bucket--usw2-az1--x-s3" && *input.Key == "data/stream.bin"
	})).Run(func(args mock.Arguments) {
		input := args.Get(1).(*s3.PutObjectInput)
		io.ReadAll(input.Body)
	}).Return(&s3.PutObjectOutput{}, nil).Once()

	wb, err := store.Create(context.Background(), "stream.bin")
	assert.NoError(t, err)

	_, err = wb.Write([]byte("streaming content"))
	assert.NoError(t, err)

	err = wb.Close()
	assert.NoError(t, err)
}

func TestListIncomplete(t *testing.T) {

	for _, page := range []*s3.ListObjectsV2Output{
		{IsTruncated: aws.Bool(true)},
		{IsTruncated: aws.Bool(true), NextContinuationToken: aws.String("stuck")},
	} {
		client := new(MockS3Client)
		client.On("ListObjectsV2", mock.Anything, mock.Anything).Return(page, nil).Twice()
		keys, err := NewStore(client, "test", "prefix").List(t.Context(), "")
		assert.ErrorContains(t, err, "incomplete listing")
		assert.Nil(t, keys)
	}
}

func TestS3Listing(t *testing.T) {
	key := types.Object{Key: aws.String("prefix/file")}
	for _, page := range []*s3.ListObjectsV2Output{
		{Contents: []types.Object{key}},
		{IsTruncated: aws.Bool(false), Contents: []types.Object{{}}},
		{IsTruncated: aws.Bool(false), Contents: []types.Object{{Key: aws.String("")}}},
		{IsTruncated: aws.Bool(false), Contents: []types.Object{{Key: aws.String("sibling/file")}}},
		{IsTruncated: aws.Bool(false), Contents: []types.Object{key, key}},
		{IsTruncated: aws.Bool(false), KeyCount: aws.Int32(2), Contents: []types.Object{key}},
		{IsTruncated: aws.Bool(false), NextContinuationToken: aws.String("more")},
		{IsTruncated: aws.Bool(false), CommonPrefixes: []types.CommonPrefix{{Prefix: aws.String("prefix/")}}},
	} {
		client := new(MockS3Client)
		client.On("ListObjectsV2", mock.Anything, mock.Anything).Return(page, nil).Twice()
		keys, err := NewStore(client, "test", "prefix").List(t.Context(), "")
		assert.ErrorContains(t, err, "incomplete listing")
		assert.Nil(t, keys)
	}
}

func TestS3Range(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", "3")
		if r.Method == http.MethodHead {
			return
		}
		if r.Header.Get("Range") == "bytes=0-2" {
			w.Header().Set("Content-Range", "bytes 0-2/3")
			w.Header().Set("X-Amz-Checksum-Crc32c", "AAAAAA==")
			w.WriteHeader(http.StatusPartialContent)
		}
		_, _ = io.WriteString(w, "abc")
	}))
	defer server.Close()
	client := s3.New(s3.Options{ResponseChecksumValidation: aws.ResponseChecksumValidationWhenSupported, Region: "us-east-1", BaseEndpoint: aws.String(server.URL), UsePathStyle: true, Credentials: aws.AnonymousCredentials{}})
	b, err := NewStore(client, "read-test", "").Open(t.Context(), "x")
	require.NoError(t, err)
	defer b.Close()
	// A response without the requested offset cannot supply partial data.
	n, err := b.ReadAt(t.Context(), make([]byte, 1), 1)
	require.Error(t, err)
	require.Zero(t, n)
	// A full-length read can still fail the SDK's checksum validation.
	_, err = b.ReadAt(t.Context(), make([]byte, 3), 0)
	require.ErrorContains(t, err, "checksum")
}

type observedBody struct {
	io.Reader
	closed bool
}

func (b *observedBody) Close() error { b.closed = true; return nil }

func TestS3Identity(t *testing.T) {
	ctx := t.Context()
	client := new(MockS3Client)
	store := NewStore(client, "test", "")
	client.On("HeadObject", mock.Anything, mock.Anything).Return(&s3.HeadObjectOutput{
		ETag: aws.String(`"one"`), VersionId: aws.String("v1"), ContentLength: aws.Int64(4),
	}, nil).Once()
	b, err := store.Open(ctx, "key")
	require.NoError(t, err)
	defer b.Close()
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	_, err = b.ReadAt(canceled, make([]byte, 1), 0)
	require.ErrorIs(t, err, context.Canceled)
	for _, tc := range []struct {
		tag, version string
		ok           bool
	}{
		{`"one"`, "v1", true}, {`"two"`, "v1", false}, {"", "v1", false}, {`"one"`, "v2", false}, {`"one"`, "", false},
	} {
		body := &observedBody{Reader: strings.NewReader("a")}
		client.On("GetObject", mock.Anything, mock.MatchedBy(func(in *s3.GetObjectInput) bool {
			return aws.ToString(in.IfMatch) == `"one"` && aws.ToString(in.Range) == "bytes=0-0" && in.VersionId == nil
		})).Return(&s3.GetObjectOutput{Body: body, ETag: aws.String(tc.tag), VersionId: aws.String(tc.version), ContentLength: aws.Int64(1), ContentRange: aws.String("bytes 0-0/4")}, nil).Once()
		buf := []byte{'?'}
		n, err := b.ReadAt(ctx, buf, 0)
		require.True(t, body.closed)
		if tc.ok {
			require.NoError(t, err)
			require.Equal(t, 1, n)
			require.Equal(t, "a", string(buf))
		} else {
			require.ErrorContains(t, err, "validator")
			require.Zero(t, n)
			require.Equal(t, "?", string(buf))
		}
	}
	failure := errors.New("response lost")
	client.On("HeadObject", mock.Anything, mock.Anything).Return(nil, errors.Join(&types.NotFound{}, failure)).Once()
	_, err = store.Open(ctx, "CURRENT")
	require.ErrorIs(t, err, failure)
	require.NotErrorIs(t, err, blobstore.ErrNotFound)
	client.AssertExpectations(t)
}
