package engine

import (
	"testing"
	"time"

	"github.com/hupe1980/vecgo/internal/manifest"
	"github.com/stretchr/testify/require"
)

func TestTimeTravel(t *testing.T) {
	ctx := t.Context()
	e, s := retainedFixture(t)
	require.NoError(t, e.Close())
	first := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	for i := range 4 {
		m, err := manifest.NewStore(s).LoadVersion(ctx, uint64(i+1))
		require.NoError(t, err)
		m.CreatedAt = first.Add(time.Duration(i) * time.Second)
		replaceManifest(t, s, m)
	}
	_, err := OpenRemote(ctx, s, WithTimestamp(time.Time{}))
	require.ErrorIs(t, err, ErrInvalidArgument)
	for _, delta := range []time.Duration{0, time.Second - time.Nanosecond} {
		r, err := OpenRemote(ctx, s, WithTimestamp(first.Add(delta)))
		require.NoError(t, err)
		require.Equal(t, uint64(1), r.Stats().ManifestID)
		require.Equal(t, 2, r.Stats().RowCount)
		_, err = r.Insert(ctx, []float32{0}, nil, nil)
		require.ErrorIs(t, err, ErrReadOnly)
		require.NoError(t, r.Close())
	}
	owner, err := OpenRemote(ctx, s, WithRetentionPolicy(RetentionPolicy{KeepVersions: 1}))
	require.NoError(t, err)
	defer owner.Close()
	require.NoError(t, owner.Vacuum(ctx))
	_, err = OpenRemote(ctx, s, WithTimestamp(first))
	require.ErrorIs(t, err, ErrNotFound)
}
