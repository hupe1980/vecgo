// Package minio adapts a MinIO client to Vecgo blob storage.
// NewStore scopes objects to a bucket and prefix. Use a separate prefix
// for each index and allow only one writer per prefix.
package minio
