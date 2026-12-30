package metadata

import (
	"cmp"
	"math"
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
		return compareGreater(value, f.Value) || compareEqual(value, f.Value)
	case OpLessThan:
		return compareLess(value, f.Value)
	case OpLessEqual:
		return compareLess(value, f.Value) || compareEqual(value, f.Value)
	case OpIn:
		return compareIn(value, f.Value)
	case OpContains:
		return compareContains(value, f.Value)
	default:
		return false
	}
}

// Matches checks that a document satisfies every filter.
func (fs *FilterSet) Matches(doc Document) bool {
	for _, filter := range fs.Filters {
		if !filter.Matches(doc) {
			return false
		}
	}
	return true
}

// MatchesInterned checks if the provided interned metadata matches all filters in the set.
func (fs *FilterSet) MatchesInterned(doc InternedDocument) bool {
	for _, f := range fs.Filters {
		v, ok := doc[unique.Make(f.Key)]
		if !ok || !f.MatchesValue(v) {
			return false
		}
	}
	return true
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
