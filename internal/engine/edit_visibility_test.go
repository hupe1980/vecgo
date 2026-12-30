package engine

import (
	"context"
	"encoding/binary"
	"math"
	"strings"
	"testing"

	"github.com/hupe1980/vecgo/internal/manifest"
	"github.com/hupe1980/vecgo/internal/segment/diskann"
	"github.com/hupe1980/vecgo/lexical/bm25"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

// Persist the boundary so the active table starts at the manifest cursor.
func nearLimit(t *testing.T, version bool) recoveryFixture {
	t.Helper()
	f := recovery(t, true, false)
	s := manifest.NewStore(f.store)
	m, err := s.Load(t.Context())
	require.NoError(t, err)
	if version {
		m.ID = math.MaxUint64 - 2
	} else {
		m.NextSegmentID = math.MaxUint64 - 2
	}
	require.NoError(t, s.Save(t.Context(), m))
	return f
}

func TestEditAdmission(t *testing.T) {
	ctx := t.Context()
	q := []float32{8, 2}
	for _, version := range []bool{false, true} {
		f := nearLimit(t, version)
		db, err := f.open()
		require.NoError(t, err)
		last, err := db.Insert(ctx, q, nil, nil)
		require.NoError(t, err)
		head, err := db.CommitVersion(ctx)
		require.NoError(t, err)
		require.NoError(t, db.Close())
		db, err = f.open(WithVerification())
		require.NoError(t, err)
		defer db.Close()
		id, err := db.Replace(ctx, last, q, nil, nil)
		require.ErrorIs(t, err, ErrIDExhausted)
		require.Zero(t, id)
		id, err = db.Insert(ctx, q, nil, nil)
		require.ErrorIs(t, err, ErrIDExhausted)
		require.Zero(t, id)
		for _, insert := range []bool{false, true} {
			add := db.BatchInsert
			if insert {
				add = db.BatchInsertDeferred
			}
			ids, err := add(ctx, [][]float32{q}, nil, nil)
			require.ErrorIs(t, err, ErrIDExhausted)
			require.Empty(t, ids)
		}
		ids, err := db.ApplyBatch(ctx, []BatchOp{{Type: OpInsert, Vector: q}})
		require.ErrorIs(t, err, ErrIDExhausted)
		require.Empty(t, ids)
		require.EqualValues(t, last, db.lastID)
		_, err = db.Get(ctx, last)
		require.NoError(t, err)
		require.NoError(t, db.Delete(ctx, 2))
		v, err := db.CommitVersion(ctx)
		require.NoError(t, err)
		require.Equal(t, head, v)
		if version {
			require.ErrorIs(t, db.Delete(ctx, last), ErrIDExhausted)
			_, err = db.Get(ctx, last)
			require.NoError(t, err)
		} else {
			require.NoError(t, db.Delete(ctx, last))
			require.NoError(t, db.Commit(ctx))
			require.EqualValues(t, uint64(math.MaxUint64), db.manifest.NextSegmentID)
			rd, err := f.open(ReadOnly(), WithVerification())
			require.NoError(t, err)
			_, err = rd.Get(ctx, last)
			require.ErrorIs(t, err, ErrNotFound)
			require.NoError(t, rd.Close())
		}
	}
}

func TestEditPublication(t *testing.T) {
	for _, version := range []bool{false, true} {
		ctx := t.Context()
		f := nearLimit(t, version)
		s := &editStore{BlobStore: f.store}
		db, err := OpenRemote(ctx, s, WithCompactionThreshold(100))
		require.NoError(t, err)
		head := db.manifest.ID
		var next model.ID
		s.before = func(key string) error {
			if strings.HasPrefix(key, "segment_") && strings.HasSuffix(key, ".bin") {
				next, err = db.Replace(ctx, 1, []float32{9, 9}, nil, nil)
				return err
			}
			return nil
		}
		require.ErrorIs(t, db.Compact([]model.SegmentID{f.info.ID}, 1), ErrIDExhausted)
		require.NotZero(t, next)
		require.Equal(t, head, db.manifest.ID)
		s.before = nil
		require.NoError(t, db.Commit(ctx))
		require.NoError(t, db.Close())
		rd, err := f.open(WithVerification())
		require.NoError(t, err)
		_, err = rd.Get(ctx, next)
		require.NoError(t, err)
		_, err = rd.Get(ctx, 1)
		require.ErrorIs(t, err, ErrNotFound)
		require.NoError(t, rd.Close())
	}
}

func TestEditVisibility(t *testing.T) {
	ctx := t.Context()
	for _, graph := range []bool{false, true} {
		f := recovery(t, true, graph)
		s := &recoveryMeter{BlobStore: f.store}
		db, err := OpenRemote(ctx, s, WithCompactionThreshold(100))
		require.NoError(t, err)
		defer db.Close()
		q := []float32{3, 2}
		a, err := db.Insert(ctx, q, nil, nil)
		require.NoError(t, err)
		b, err := db.Insert(ctx, q, nil, nil)
		require.NoError(t, err)
		for _, id := range []model.ID{1, 3, 4, 5, 5} {
			require.NoError(t, db.Delete(ctx, id))
		}
		require.Equal(t, 4, db.Stats().TombstoneCount)
		s.reads, s.ranges = 0, 0
		var st model.QueryStats
		got, err := db.Search(ctx, q, 8, func(o *model.SearchOptions) { o.Stats = &st })
		require.NoError(t, err)
		require.Len(t, got, 2)
		require.Equal(t, a, got[0].ID)
		require.Equal(t, b, got[1].ID)
		require.Equal(t, 1, st.SegmentsSearched)
		require.Len(t, st.SegmentStats, 1)
		require.EqualValues(t, 2, st.DistanceComputations)
		require.Zero(t, s.reads+s.ranges)
		require.NoError(t, db.Commit(ctx))
		require.NoError(t, db.Compact([]model.SegmentID{f.info.ID}, 1))
		require.Zero(t, db.Stats().TombstoneCount)
		rd, err := f.open(WithVerification(), ReadOnly())
		require.NoError(t, err)
		got, err = rd.Search(ctx, q, 8)
		require.NoError(t, err)
		require.Len(t, got, 2)
		require.Equal(t, a, got[0].ID)
		require.Equal(t, b, got[1].ID)
		require.NoError(t, rd.Close())
	}
}

func TestEditFailureStats(t *testing.T) {
	ctx := t.Context()
	f := recovery(t, true, false)
	db, err := f.open(WithLexicalIndex(bm25.New(), "text"))
	require.NoError(t, err)
	defer db.Close()
	var st model.QueryStats
	opt := func(o *model.SearchOptions) { o.Stats = &st }
	check := func(got []model.Candidate, err error) {
		t.Helper()
		require.Error(t, err)
		require.Empty(t, got)
		require.Zero(t, st)
		st.Strategy = "old"
	}
	st.Strategy = "old"
	check(db.Search(ctx, nil, 2, opt))
	check(db.HybridSearch(ctx, nil, "x", 2, 60, opt))
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	check(db.TextSearch(canceled, "x", 2, opt))
	check(db.SearchIDs(ctx, nil, []model.ID{1}, 2, opt))
}

func TestEditSparse(t *testing.T) {
	db := &Engine{tombstones: make(map[model.SegmentID]*deletedRows)}
	for _, row := range []uint32{math.MaxUint32, 0, 64, 63, 64, math.MaxUint32} {
		db.markDeleted(1, row)
	}
	d := db.tombstones[1]
	want := []uint32{0, 63, 64, math.MaxUint32}
	require.Equal(t, len(want), d.size())
	require.Len(t, d.words, 3)
	for _, row := range want {
		require.False(t, d.Matches(row))
	}
	require.True(t, d.Matches(65))
	require.True(t, db.tombstones[2].Matches(0))
	got := d.rows()
	require.Equal(t, want, got)
	got[0] = 42
	require.Equal(t, want, d.rows())
}

// A corrupt score after the heap fills used to disappear as a losing row.
func TestEditScoreIntegrity(t *testing.T) {
	ctx := t.Context()
	for _, remote := range []bool{false, true} {
		for _, bad := range []float32{float32(math.NaN()), float32(math.Inf(1))} {
			f := recovery(t, remote, true)
			data := f.read(t, f.info.Path)
			h, err := diskann.DecodeHeader(data)
			require.NoError(t, err)
			offset := h.VectorOffset + 4*uint64(h.Dim)*(uint64(h.RowCount)-1)
			binary.LittleEndian.PutUint32(data[offset:], math.Float32bits(bad))
			require.NoError(t, f.store.Put(ctx, f.info.Path, data))
			db, err := f.open()
			require.NoError(t, err)
			defer db.Close()
			for _, exact := range []bool{true, false} {
				var st model.QueryStats
				got, err := db.Search(ctx, []float32{1, 2}, 1, func(o *model.SearchOptions) { o.Exact = exact; o.Stats = &st })
				require.ErrorIs(t, err, ErrCorrupt)
				require.Empty(t, got)
				require.Zero(t, st)
			}
		}
	}
}
