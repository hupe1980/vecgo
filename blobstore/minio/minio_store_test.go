package minio

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/minio/minio-go/v7"
	"github.com/minio/minio-go/v7/pkg/credentials"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestMinioStore_Integration requires a running MinIO instance.
// Skip if not available.
func TestMinioStore_Integration(t *testing.T) {
	endpoint := "localhost:9000"
	accessKey := "minioadmin"
	secretKey := "minioadmin"
	bucket := "test-vecgo"

	client, err := minio.New(endpoint, &minio.Options{
		Creds:  credentials.NewStaticV4(accessKey, secretKey, ""),
		Secure: false,
	})
	if err != nil {
		t.Skipf("MinIO client creation failed: %v", err)
	}

	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()

	// Check if MinIO is reachable
	_, err = client.ListBuckets(ctx)
	if err != nil {
		t.Skipf("MinIO not available: %v", err)
	}

	// Ensure bucket exists
	exists, err := client.BucketExists(ctx, bucket)
	require.NoError(t, err)
	if !exists {
		err = client.MakeBucket(ctx, bucket, minio.MakeBucketOptions{})
		require.NoError(t, err)
	}

	store := NewStore(client, bucket, fmt.Sprintf("test-vecgo-%d/", time.Now().UnixNano()))

	// Test Put and Open
	data := []byte("hello minio world")
	err = store.Put(ctx, "test.txt", data)
	require.NoError(t, err)

	blob, err := store.Open(ctx, "test.txt")
	require.NoError(t, err)
	require.Equal(t, int64(len(data)), blob.Size())

	buf := make([]byte, len(data))
	n, err := blob.ReadAt(ctx, buf, 0)
	require.NoError(t, err)
	require.Equal(t, len(data), n)
	require.Equal(t, data, buf)
	require.NoError(t, blob.Close())

	// Test ReadRange
	blob2, err := store.Open(ctx, "test.txt")
	require.NoError(t, err)
	rc, err := blob2.ReadRange(ctx, 6, 5)
	require.NoError(t, err)
	partBuf, err := io.ReadAll(rc)
	require.NoError(t, err)
	assert.Equal(t, "minio", string(partBuf))
	require.NoError(t, rc.Close())
	require.NoError(t, blob2.Close())

	// Test List
	names, err := store.List(ctx, "")
	require.NoError(t, err)
	assert.Contains(t, names, "test.txt")

	// Test Delete
	err = store.Delete(ctx, "test.txt")
	require.NoError(t, err)

	// Verify deleted
	_, err = store.Open(ctx, "test.txt")
	require.Error(t, err)

	// Test Create (streaming)
	wb, err := store.Create(ctx, "stream.txt")
	require.NoError(t, err)
	_, err = wb.Write([]byte("streamed data"))
	require.NoError(t, err)
	err = wb.Close()
	require.NoError(t, err)

	blob3, err := store.Open(ctx, "stream.txt")
	require.NoError(t, err)
	assert.Equal(t, int64(13), blob3.Size())
	require.NoError(t, blob3.Close())

	// Cleanup
	_ = store.Delete(ctx, "stream.txt")
}

func TestMinioRange(t *testing.T) {
	for _, interval := range []string{"bytes 1-2/4", "", "bytes 2-3/4"} {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Last-Modified", "Wed, 01 Jan 2025 12:00:00 GMT")
			if r.Method == http.MethodHead {
				w.Header().Set("Content-Length", "4")
				return
			}
			if r.Header.Get("Range") != "bytes=1-2" {
				t.Errorf("unexpected range %q", r.Header.Get("Range"))
			}
			if interval == "" {
				_, _ = io.WriteString(w, "abcd")
				return
			}
			w.Header().Set("Content-Range", interval)
			w.Header().Set("Content-Length", "2")
			w.WriteHeader(http.StatusPartialContent)
			_, _ = io.WriteString(w, "bc")
		}))
		defer server.Close()
		c, err := minio.New(server.Listener.Addr().String(), &minio.Options{Region: "us-east-1", Creds: credentials.NewStaticV4("", "", "")})
		require.NoError(t, err)
		b, err := NewStore(c, "read-test", "").Open(t.Context(), "x")
		require.NoError(t, err)
		buf := make([]byte, 2)
		n, err := b.ReadAt(t.Context(), buf, 1)
		if interval == "bytes 1-2/4" {
			require.NoError(t, err)
			require.Equal(t, "bc", string(buf))
		} else {
			require.Error(t, err)
			require.Zero(t, n)
		}
		require.NoError(t, b.Close())
	}
}

func TestMinioIdentity(t *testing.T) {
	for _, tc := range []struct {
		tag, version string
		ok           bool
	}{
		{`"one"`, "v1", true}, {`"two"`, "v1", false}, {"", "v1", false}, {`"one"`, "v2", false}, {`"one"`, "", false},
	} {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Last-Modified", "Wed, 01 Jan 2025 12:00:00 GMT")
			if r.Method == http.MethodHead {
				w.Header().Set("Content-Length", "4")
				w.Header().Set("ETag", `"one"`)
				w.Header().Set("X-Amz-Version-Id", "v1")
				return
			}
			assert.Equal(t, `"one"`, r.Header.Get("If-Match"))
			assert.Equal(t, "bytes=0-0", r.Header.Get("Range"))
			w.Header().Set("Content-Length", "1")
			w.Header().Set("Content-Range", "bytes 0-0/4")
			w.Header().Set("ETag", tc.tag)
			w.Header().Set("X-Amz-Version-Id", tc.version)
			w.WriteHeader(http.StatusPartialContent)
			_, _ = io.WriteString(w, "a")
		}))
		c, err := minio.New(server.Listener.Addr().String(), &minio.Options{Region: "us-east-1", Creds: credentials.NewStaticV4("", "", "")})
		require.NoError(t, err)
		b, err := NewStore(c, "read-test", "").Open(t.Context(), "x")
		require.NoError(t, err)
		buf := []byte{'?'}
		n, err := b.ReadAt(t.Context(), buf, 0)
		server.Close()
		if tc.ok {
			require.NoError(t, err)
			require.Equal(t, 1, n)
			require.Equal(t, "a", string(buf))
		} else {
			require.ErrorContains(t, err, "validator")
			require.Zero(t, n)
			require.Equal(t, "?", string(buf))
		}
		require.NoError(t, b.Close())
	}
}

func TestMinioListing(t *testing.T) {
	for _, key := range []string{"", "wrong", "MANIFEST-000001.bin"} {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/xml")
			_, _ = fmt.Fprintf(w, "<ListBucketResult><IsTruncated>false</IsTruncated><KeyCount>2</KeyCount><Contents><Key>MANIFEST-000001.bin</Key></Contents><Contents><Key>%s</Key></Contents></ListBucketResult>", key)
		}))
		c, err := minio.New(server.Listener.Addr().String(), &minio.Options{Region: "us-east-1", Creds: credentials.NewStaticV4("", "", "")})
		require.NoError(t, err)
		keys, err := NewStore(c, "read-test", "").List(t.Context(), "MANIFEST-")
		server.Close()
		require.ErrorContains(t, err, "incomplete listing")
		require.Nil(t, keys)
	}
}
