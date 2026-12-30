package engine

import (
	"encoding/binary"
	"fmt"
	"testing"

	"github.com/hupe1980/vecgo/internal/segment/diskann"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

func TestSelectionIdentity(t *testing.T) {
	e := readFixture(t)
	ref := e.current.Load().sortedSegments[0]
	ref.Segment = wrongKey{ref.Segment}
	filter := metadata.NewFilterSet(metadata.Filter{Key: "text", Operator: metadata.OpEqual, Value: metadata.String("absent")})
	var terminal error
	for rec, err := range e.Scan(t.Context(), WithScanFilter(filter), WithScanFields(IDField)) {
		require.Nil(t, rec)
		terminal = err
	}
	require.ErrorIs(t, terminal, ErrCorrupt)
	require.Empty(t, e.readPins)
}

func TestSelectionIntegrity(t *testing.T) {
	for _, remote := range []bool{false, true} {
		for _, damage := range []string{"past-end", "prefix", "suffix", "backwards", "encoding"} {
			t.Run(fmt.Sprintf("remote=%t/%s", remote, damage), func(t *testing.T) {
				ctx := t.Context()
				f := recovery(t, remote, true)
				data := f.read(t, f.info.Path)
				h, err := diskann.DecodeHeader(data)
				require.NoError(t, err)
				offsets := data[h.MetadataOffset:]
				docs := offsets[(int(h.RowCount)+1)*8:]
				last := offsets[int(h.RowCount)*8:]
				switch damage {
				case "past-end":
					for i := 1; i < 3; i++ {
						binary.LittleEndian.PutUint64(offsets[i*8:], uint64(len(docs))+1)
					}
				case "prefix":
					binary.LittleEndian.PutUint64(offsets, binary.LittleEndian.Uint64(offsets[8:]))
				case "suffix":
					binary.LittleEndian.PutUint64(last, binary.LittleEndian.Uint64(offsets[(int(h.RowCount)-1)*8:]))
				case "backwards":
					binary.LittleEndian.PutUint64(offsets[16:], 1)
				case "encoding":
					docs[0] = 0xff
				}
				require.NoError(t, f.store.Put(ctx, f.info.Path, data))
				db, err := f.open()
				require.NoError(t, err)
				defer db.Close()
				filter := metadata.NewFilterSet(metadata.Filter{Key: "absent", Operator: metadata.OpEqual, Value: metadata.Int(3)})
				var st model.QueryStats
				hits, err := db.Search(ctx, []float32{1, 2}, 1, WithFilter(filter), func(o *model.SearchOptions) { o.Stats = &st })
				require.ErrorIs(t, err, ErrCorrupt)
				require.Nil(t, hits)
				require.Zero(t, st)
				// Project every row, including the one with two equal invalid offsets.
				failures := 0
				for _, id := range []model.ID{1, 3, 4, 5} {
					loc, ok := db.pkIndex.Get(id)
					require.True(t, ok)
					_, err = db.Get(ctx, id, MetadataField)
					if damage == "past-end" && loc.RowID == 1 {
						require.ErrorIs(t, err, ErrCorrupt)
					}
					if err != nil {
						require.ErrorIs(t, err, ErrCorrupt)
						failures++
					}
				}
				require.Positive(t, failures)
				require.Empty(t, db.readPins)
			})
		}
	}
}
