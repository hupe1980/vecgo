package metadata

import (
	"cmp"
	"encoding/json"
	"errors"
	"math"
	"slices"
	"strings"
	"unique"
)

// Matches checks if the provided metadata matches this filter.
func (f *Filter) Matches(doc Document) bool {
	value, exists := doc[f.Key]
	return exists && f.MatchesValue(value)
}

// MatchesValue checks if the provided value matches this filter.
func (f *Filter) MatchesValue(value Value) bool {
	switch f.Operator {
	case OpEqual:
		return compareEqual(value, f.Value)
	case OpNotEqual:
		return !compareEqual(value, f.Value)
	case OpGreaterThan:
		return compareGreater(value, f.Value)
	case OpGreaterEqual:
		c, ok := numericOrder(value, f.Value)
		return ok && c >= 0
	case OpLessThan:
		return compareLess(value, f.Value)
	case OpLessEqual:
		c, ok := numericOrder(value, f.Value)
		return ok && c <= 0
	case OpIn:
		return compareIn(value, f.Value)
	case OpContains:
		return compareContains(value, f.Value)
	default:
		return false
	}
}

// FilterSet owns a conjunction of predicates. Its zero value matches every
// document. Use NewFilterSet to capture inputs for reuse across queries.
type FilterSet struct {
	terms []term
	err   error
}

type term struct {
	Filter
	key        unique.Handle[string]
	members    map[scalar]struct{}
	scalarList bool
}

// NewFilterSet snapshots the predicates, including nested arrays. Invalid
// operands are reported by Validate and by queries that use the set.
func NewFilterSet(filters ...Filter) *FilterSet {
	fs := &FilterSet{terms: make([]term, len(filters))}
	for i, f := range filters {
		if err := f.validate(); err != nil {
			return &FilterSet{err: err}
		}
		f.Value = f.Value.clone()
		t := term{Filter: f, key: unique.Make(f.Key)}
		if f.Operator == OpIn {
			t.prepareList()
		}
		fs.terms[i] = t
	}
	return fs
}

// Validate returns the first invalid predicate, if any.
func (fs *FilterSet) Validate() error {
	if fs == nil {
		return nil
	}
	return fs.err
}

// Len returns the number of conditions.
func (fs *FilterSet) Len() int {
	if fs == nil {
		return 0
	}
	return len(fs.terms)
}

// At returns an owned condition. Scalar membership lists contain distinct
// choices in first-occurrence order.
func (fs *FilterSet) At(i int) Filter {
	f := fs.terms[i].Filter
	f.Value = f.Value.clone()
	return f
}

// ScalarList is a read-only view of distinct scalar choices for one field.
type ScalarList struct {
	Key    string
	values []Value
}

// Len returns the number of distinct choices.
func (l ScalarList) Len() int { return len(l.values) }

// At returns the choice at index i in first-occurrence order.
func (l ScalarList) At(i int) Value { return l.values[i] }

// ScalarChoices returns a view for an OpIn condition containing only
// scalars, including an empty list. Other conditions return false.
func (fs *FilterSet) ScalarChoices(i int) (ScalarList, bool) {
	t := &fs.terms[i]
	if !t.scalarList {
		return ScalarList{}, false
	}
	return ScalarList{Key: t.Key, values: t.Value.A}, true
}

// Clone shares immutable conditions while isolating replacement of the set.
func (fs *FilterSet) Clone() *FilterSet {
	if fs == nil {
		return nil
	}
	snapshot := *fs
	return &snapshot
}

// And combines two conjunctions without rebuilding their membership sets.
func (fs *FilterSet) And(other *FilterSet) *FilterSet {
	if fs == nil {
		return other.Clone()
	}
	if other == nil || fs.err != nil {
		return fs.Clone()
	}
	if other.err != nil {
		return other.Clone()
	}
	return &FilterSet{terms: slices.Concat(fs.terms, other.terms)}
}

type filterJSON struct{ Filters []Filter }

// MarshalJSON encodes an empty conjunction with an empty Filters array.
func (fs FilterSet) MarshalJSON() ([]byte, error) {
	if fs.err != nil {
		return nil, fs.err
	}
	out := filterJSON{Filters: make([]Filter, len(fs.terms))}
	for i := range fs.terms {
		out.Filters[i] = fs.terms[i].Filter
	}
	return json.Marshal(out)
}

// UnmarshalJSON replaces the set only after validating the Filters array.
// Use {"Filters":[]} to explicitly match all documents.
func (fs *FilterSet) UnmarshalJSON(b []byte) error {
	var raw filterJSON
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	if raw.Filters == nil {
		return errors.New("metadata: filter set requires a Filters array")
	}
	next := NewFilterSet(raw.Filters...)
	if next.err != nil {
		return next.err
	}
	*fs = *next
	return nil
}

// scalar is comparable without string formatting. Keep the integer domain
// intact. Only integral floats in [-2^63, 2^63) can share an integer key.
type scalar struct {
	kind Kind
	bits uint64
	text unique.Handle[string]
}

func scalarKey(v Value) scalar {
	key := scalar{kind: v.Kind}
	switch v.Kind {
	case KindInt:
		key.bits = uint64(v.I64)
	case KindFloat:
		if x := v.F64; x >= -0x1p63 && x < 0x1p63 && float64(int64(x)) == x {
			key.kind, key.bits = KindInt, uint64(int64(x))
		} else {
			key.bits = math.Float64bits(x)
		}
	case KindBool:
		if v.B {
			key.bits = 1
		}
	case KindString:
		key.text = v.s
	}
	return key
}

// An array is a single choice and requires structural equality. Keep that
// list on the general path. Short scalar lists avoid building a map.
func (t *term) prepareList() {
	choices := t.Value.A
	for i := range choices {
		if choices[i].Kind == KindArray {
			return
		}
	}
	t.scalarList = true
	const hashThreshold = 4
	if len(choices) >= hashThreshold {
		t.members = make(map[scalar]struct{}, len(choices))
	}
	out := choices[:0]
	for _, v := range choices {
		if t.members != nil {
			key := scalarKey(v)
			if _, ok := t.members[key]; ok {
				continue
			}
			t.members[key] = struct{}{}
		} else if compareIn(v, Array(out)) {
			continue
		}
		out = append(out, v)
	}
	clear(choices[len(out):])
	t.Value.A = out
}

func (t *term) matches(v Value) bool {
	if t.members == nil {
		return t.MatchesValue(v)
	}
	_, ok := t.members[scalarKey(v)]
	return ok
}

// Matches reports whether all predicates hold in doc.
func (fs *FilterSet) Matches(doc Document) bool {
	if fs == nil {
		return true
	}
	for i := range fs.terms {
		t := &fs.terms[i]
		v, ok := doc[t.Key]
		if !ok || !t.matches(v) {
			return false
		}
	}
	return fs.err == nil
}

// MatchesInterned evaluates a document with interned field names.
func (fs *FilterSet) MatchesInterned(doc InternedDocument) bool {
	if fs == nil {
		return true
	}
	for i := range fs.terms {
		t := &fs.terms[i]
		v, ok := doc[t.key]
		if !ok || !t.matches(v) {
			return false
		}
	}
	return fs.err == nil
}

func compareEqual(a, b Value) bool {
	if a.Kind == KindNull && b.Kind == KindNull {
		return true
	}
	if a.Kind == KindNull || b.Kind == KindNull {
		return false
	}

	if isNumber(a) && isNumber(b) {
		return compareNumbers(a, b)
	}

	if a.Kind != b.Kind {
		return false
	}

	return compareSameKind(a, b)
}

// Avoid rounding an integer to the adjacent float above 2^53.
func compareIntFloat(i int64, f float64) int {
	if f >= 1<<63 {
		return -1
	}
	if f < -1<<63 {
		return 1
	}
	if c := cmp.Compare(i, int64(f)); c != 0 {
		return c
	}
	return cmp.Compare(float64(i), f)
}

func numericOrder(a, b Value) (int, bool) {
	if !isNumber(a) || !isNumber(b) || (a.Kind == KindFloat && math.IsNaN(a.F64)) || (b.Kind == KindFloat && math.IsNaN(b.F64)) {
		return 0, false
	}
	if a.Kind == KindInt {
		if b.Kind == KindInt {
			return cmp.Compare(a.I64, b.I64), true
		}
		return compareIntFloat(a.I64, b.F64), true
	}
	if b.Kind == KindInt {
		return -compareIntFloat(b.I64, a.F64), true
	}
	return cmp.Compare(a.F64, b.F64), true
}

func compareNumbers(a, b Value) bool { c, ok := numericOrder(a, b); return ok && c == 0 }

func compareSameKind(a, b Value) bool {
	switch a.Kind {
	case KindString:
		return a.s == b.s
	case KindBool:
		return a.B == b.B
	case KindArray:
		if len(a.A) != len(b.A) {
			return false
		}
		for i := range a.A {
			if !compareEqual(a.A[i], b.A[i]) {
				return false
			}
		}
		return true
	default:
		return false
	}
}

func compareGreater(a, b Value) bool { c, ok := numericOrder(a, b); return ok && c > 0 }
func compareLess(a, b Value) bool    { c, ok := numericOrder(a, b); return ok && c < 0 }

func compareIn(a, b Value) bool {
	if b.Kind != KindArray {
		return false
	}
	for _, item := range b.A {
		if compareEqual(a, item) {
			return true
		}
	}
	return false
}

func compareContains(a, b Value) bool {
	if a.Kind != KindString || b.Kind != KindString {
		return false
	}
	return strings.Contains(a.s.Value(), b.s.Value())
}

func isNumber(v Value) bool {
	return v.Kind == KindInt || v.Kind == KindFloat
}
