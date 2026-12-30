package vecgo_test

import (
	"testing"

	"github.com/hupe1980/vecgo"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/stretchr/testify/require"
)

func TestReplaceClient(t *testing.T) {
	ctx, dir := t.Context(), t.TempDir()
	db, err := vecgo.Open(ctx, vecgo.Local(dir), vecgo.Create(2, vecgo.MetricL2))
	require.NoError(t, err)
	defer db.Close()
	old, err := db.Insert(ctx, []float32{1, 2}, nil, []byte("before"))
	require.NoError(t, err)
	ver, err := db.CommitVersion(ctx)
	require.NoError(t, err)
	v := []float32{3, 4}
	doc := metadata.Document{"name": metadata.String("violet")}
	body := []byte("new")
	id, err := db.Replace(ctx, old, v, doc, body)
	require.NoError(t, err)
	require.Greater(t, id, old)
	v[0] = 10
	clear(doc)
	clear(body)
	got, err := db.Get(ctx, id)
	require.NoError(t, err)
	require.Equal(t, []float32{3, 4}, got.Vector)
	require.Equal(t, "violet", got.Metadata["name"].StringValue())
	require.Equal(t, "new", string(got.Payload))
	_, err = db.Get(ctx, old)
	require.ErrorIs(t, err, vecgo.ErrNotFound)
	_, err = db.Replace(ctx, old, v, nil, nil)
	require.ErrorIs(t, err, vecgo.ErrNotFound)
	withFields, err := db.CommitVersion(ctx)
	require.NoError(t, err)
	last, err := db.Replace(ctx, id, v, nil, nil)
	require.NoError(t, err)
	require.NoError(t, db.Commit(ctx))
	got, err = db.Get(ctx, last)
	require.NoError(t, err)
	require.Empty(t, got.Metadata)
	require.Nil(t, got.Payload)
	// The default retention policy keeps the prior edition through vacuum.
	require.NoError(t, db.Vacuum(ctx))
	prior, err := vecgo.Open(ctx, vecgo.Local(dir), vecgo.WithVersion(withFields), vecgo.WithVerification())
	require.NoError(t, err)
	defer prior.Close()
	got, err = prior.Get(ctx, id)
	require.NoError(t, err)
	require.Equal(t, "violet", got.Metadata["name"].StringValue())
	require.Equal(t, "new", string(got.Payload))
	rd, err := vecgo.Open(ctx, vecgo.Local(dir), vecgo.WithVersion(ver))
	require.NoError(t, err)
	defer rd.Close()
	got, err = rd.Get(ctx, old)
	require.NoError(t, err)
	require.Equal(t, "before", string(got.Payload))
	_, err = rd.Replace(ctx, old, v, nil, nil)
	require.ErrorIs(t, err, vecgo.ErrReadOnly)
}
