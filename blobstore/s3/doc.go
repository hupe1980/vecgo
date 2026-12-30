// Package s3 implements blob storage for S3 and S3 Express One Zone.
//
// Pass an AWS SDK for Go v2 S3 client and a dedicated prefix.
//
//	store := s3.NewStore(client, "my-bucket", "vectors/")
//	db, err := vecgo.Open(ctx, vecgo.Remote(store), vecgo.Create(128, vecgo.MetricL2))
//
// Use NewExpressStore for directory buckets. Coordinate one writer per
// prefix. Conditional creation of one object cannot serialize a whole commit.
package s3
