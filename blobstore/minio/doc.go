// Package minio adapts a MinIO client to Vecgo blob storage.
// NewStore scopes objects to a bucket and prefix. Use a separate prefix
// for each index and allow only one writer per prefix. Set request deadlines
// and use an endpoint with complete listings. The object iterator hides page
// metadata. Range reads check the ETag and version ID when available.
package minio
