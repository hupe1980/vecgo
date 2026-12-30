package metadata

import (
	"encoding/json"
	"math"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestSelectionEquality(t *testing.T) {
	cases := []struct {
		needle      Value
		same, other []Value
	}{
		{Int(1 << 53), []Value{Float(1 << 53)}, []Value{Int(1<<53 + 1)}},
		{Int(1<<53 + 1), []Value{Int(1<<53 + 1)}, []Value{Float(1 << 53), Float(1<<53 + 2)}},
		{Int(math.MinInt64), []Value{Float(-0x1p63)}, []Value{Float(0x1p63)}},
		{Float(0x1p63), []Value{Float(0x1p63)}, []Value{Int(math.MaxInt64), Int(math.MinInt64)}},
		{Float(math.Copysign(0, -1)), []Value{Int(0), Float(0)}, []Value{Bool(false), String("0"), Null()}},
		{Float(-0.5), []Value{Float(-0.5)}, []Value{Int(0), Int(-1)}},
		{Null(), []Value{Null()}, []Value{Bool(false), Int(0), String("null")}},
		{Bool(false), []Value{Bool(false)}, []Value{Bool(true), String("false")}},
		{String("x"), []Value{String("x")}, []Value{String("xy"), String("X"), Strings([]string{"x"})}},
		{Array([]Value{Ints([]int{1})}), []Value{Array([]Value{Floats([]float64{1})})}, []Value{Int(1), Ints([]int{1})}},
	}
	for _, tc := range cases {
		for _, n := range []int{1, 3, 4, 16, 128} {
			choices := make([]Value, n)
			for i := range choices {
				choices[i] = String("other")
			}
			choices[n-1] = tc.needle
			fs := NewFilterSet(Filter{"x", OpIn, Array(choices)})
			require.NoError(t, fs.Validate())
			require.False(t, fs.Matches(nil))
			for want, values := range map[bool][]Value{true: tc.same, false: tc.other} {
				for _, v := range values {
					doc := Document{"x": v}
					require.Equal(t, want, fs.Matches(doc))
					require.Equal(t, want, fs.MatchesInterned(Intern(doc)))
					raw, err := doc.MarshalBinary()
					require.NoError(t, err)
					ok, err := fs.MatchesBinary(raw)
					require.NoError(t, err)
					require.Equal(t, want, ok)
				}
			}
		}
	}
}

func TestSelectionOwnership(t *testing.T) {
	raw := []Filter{{Key: "tags", Operator: OpIn, Value: Array([]Value{Ints([]int{1, 2})})}}
	fs := NewFilterSet(raw...)
	raw[0].Key = "other"
	raw[0].Value.A[0].A[0] = Int(9)
	fs.At(0).Value.A[0].A[1] = Int(8)
	doc := Document{"tags": Ints([]int{1, 2})}
	require.True(t, fs.Matches(doc))
	snapshot := fs.Clone()
	combined := fs.And(nil)
	reverse := (*FilterSet)(nil).And(fs)
	data, err := json.Marshal(fs)
	require.NoError(t, err)
	var copy FilterSet
	require.NoError(t, json.Unmarshal(data, &copy))
	require.True(t, copy.Matches(doc))
	require.Error(t, json.Unmarshal([]byte(`{"Filters":[{"Operator":"unknown"}]}`), fs))
	require.True(t, fs.Matches(doc))
	*fs = *NewFilterSet(Filter{"x", OpIn, Array(nil)})
	require.False(t, fs.Matches(doc))
	require.True(t, snapshot.Matches(doc))
	require.True(t, combined.Matches(doc))
	require.True(t, reverse.Matches(doc))
	require.True(t, snapshot.And(&copy).Matches(doc))
}

func TestSelectionEmptySlice(t *testing.T) {
	value := Int(1)
	value.A = []Value{Int(2)}[:0]
	fs := NewFilterSet(Filter{"x", OpEqual, value})
	require.NoError(t, fs.Validate())
	require.Zero(t, cap(fs.At(0).Value.A))
}

func TestPlanningDecode(t *testing.T) {
	fs := NewFilterSet(Filter{"price", OpEqual, Int(1)})
	for _, raw := range []string{"null", "{}", `{"Filter":[]}`, `{"Filters":null}`, `{"Filters":[{"Operator":"invalid"}]}`} {
		require.Error(t, json.Unmarshal([]byte(raw), fs), raw)
		require.False(t, fs.Matches(nil))
		require.True(t, fs.Matches(Document{"price": Int(1)}))
	}
	require.NoError(t, json.Unmarshal([]byte(`{"Filters":[]}`), fs))
	require.True(t, fs.Matches(nil))
}

func TestPlanningOwnership(t *testing.T) {
	input := []Value{Int(1), Float(1), String("book"), Null()}
	fs := NewFilterSet(Filter{"x", OpIn, Array(input)}, Filter{"other", OpIn, Array(nil)}, Filter{"nested", OpIn, Array([]Value{Ints([]int{1})})})
	input[0] = Int(7)
	list, ok := fs.ScalarChoices(0)
	require.True(t, ok)
	require.Equal(t, "x", list.Key)
	require.Equal(t, 3, list.Len())
	require.Equal(t, String("book"), list.At(1))
	require.Equal(t, Null(), list.At(2))
	empty, ok := fs.ScalarChoices(1)
	require.True(t, ok)
	require.Zero(t, empty.Len())
	_, ok = fs.ScalarChoices(2)
	require.False(t, ok)
	for range 8 {
		t.Run("share", func(t *testing.T) {
			t.Parallel()
			copy := fs.At(0)
			copy.Value.A[0] = Int(8)
			choice := list.At(0)
			require.Nil(t, choice.A)
			choice.I64++
			require.Equal(t, Int(1), list.At(0))
			require.Equal(t, Int(1), fs.At(0).Value.A[0])
			require.Equal(t, int64(2), choice.I64)
		})
	}
}
