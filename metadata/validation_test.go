package metadata

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestDecodeReplacement(t *testing.T) {
	doc := Document{"tenant": String("stale")}
	want := Document{"n": Int(2)}
	data, err := want.MarshalBinary()
	require.NoError(t, err)
	require.NoError(t, doc.UnmarshalBinary(data))
	require.Equal(t, want, doc)
	for _, bad := range [][]byte{append(data, 0), binary.AppendUvarint(nil, math.MaxUint64), binary.AppendUvarint([]byte{1, 0, byte(KindArray)}, math.MaxUint64)} {
		require.Error(t, doc.UnmarshalBinary(bad))
		require.Equal(t, want, doc)
	}
	require.NoError(t, doc.UnmarshalBinaryInto([]byte{0}))
	require.Empty(t, doc)
	v := String("stale")
	encoded, err := json.Marshal(Int(1))
	require.NoError(t, err)
	require.NoError(t, json.Unmarshal(encoded, &v))
	require.Equal(t, Int(1), v)
	require.Error(t, json.Unmarshal([]byte(`{"k":255}`), &v))
	require.Equal(t, Int(1), v)
	require.NoError(t, json.Unmarshal([]byte("null"), &v))
	require.Equal(t, Null(), v)
	_, err = json.Marshal(Value{Kind: KindString})
	require.Error(t, err)
}

func TestRawSchemaParity(t *testing.T) {
	for _, x := range []any{[]bool{true}, []Value{String("a")}, uint64(math.MaxUint64), float64(42), 42, nil, math.Inf(1)} {
		for _, kind := range []FieldType{FieldTypeAny, FieldTypeArray, FieldTypeInt} {
			schema := Schema{"x": kind}
			raw := map[string]any{"x": x}
			doc, err := FromMap(raw)
			require.Equal(t, err == nil && schema.Validate(doc) == nil, schema.ValidateMap(raw) == nil)
		}
	}
	circular := make([]Value, 1)
	circular[0] = Array(circular)
	require.Error(t, Schema(nil).Validate(Document{"bad": circular[0]}))
	raw := make([]any, 1)
	raw[0] = raw
	_, err := FromAny(raw)
	require.Error(t, err)
}

func TestNonfiniteValue(t *testing.T) {
	for _, n := range []float64{math.NaN(), math.Inf(-1), math.Inf(1)} {
		_, err := (Document{"x": Float(n)}).MarshalBinary()
		require.Error(t, err)
	}
}

func TestPredicateValidation(t *testing.T) {
	for _, f := range []Filter{{Operator: OpGreaterEqual, Value: Null()}, {Operator: OpLessEqual, Value: Bool(true)}, {Operator: OpGreaterThan, Value: String("foo")}, {Operator: OpContains, Value: Int(2)}} {
		require.Error(t, NewFilterSet(f).Validate())
		require.False(t, f.MatchesValue(f.Value))
	}
	fs := NewFilterSet(Filter{Key: "x", Operator: OpEqual, Value: Int(1)}, Filter{Key: "y", Operator: OpEqual, Value: Int(2)})
	x := []byte{1, 'x', byte(KindInt), 2}
	for _, data := range [][]byte{
		append(append([]byte{2}, x...), x...), append([]byte{2}, x...), append(append([]byte{1}, x...), 9), append([]byte{2, 1, 'z', byte(KindBool), 2}, x...),
	} {
		ok, err := fs.MatchesBinary(data)
		require.Error(t, err)
		require.False(t, ok)
	}
	require.Error(t, Schema(nil).Validate(Document{"x": {Kind: KindInt, I64: 1, F64: math.NaN()}}))
	require.NotEqual(t, Strings([]string{"a\x1fs:b"}).Key(), Strings([]string{"a", "b"}).Key())
}
