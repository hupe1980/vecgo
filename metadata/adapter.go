package metadata

import (
	"fmt"
	"math"
)

// FromAny converts a Go value into a typed Value.
// Unsigned integers must fit in an int64. Arrays can mix supported types.
func FromAny(v any) (Value, error) {
	val, err := fromAny(v, 0)
	if err == nil {
		err = val.validate(0)
	}
	return val, err
}

func fromAny(v any, depth int) (Value, error) {
	if depth > maxDepth {
		return Value{}, errInvalidLength
	}
	switch x := v.(type) {
	case nil:
		return Null(), nil
	case Value:
		return x, nil
	case bool:
		return Bool(x), nil
	case string:
		return String(x), nil
	case float64:
		return Float(x), nil
	case float32:
		return Float(float64(x)), nil
	case int:
		return Int(int64(x)), nil
	case int8:
		return Int(int64(x)), nil
	case int16:
		return Int(int64(x)), nil
	case int32:
		return Int(int64(x)), nil
	case int64:
		return Int(x), nil
	case uint:
		return unsigned(uint64(x))
	case uint8:
		return Int(int64(x)), nil
	case uint16:
		return Int(int64(x)), nil
	case uint32:
		return Int(int64(x)), nil
	case uint64:
		return unsigned(x)
	case []Value:
		return Array(x), nil
	case []any:
		arr := make([]Value, len(x))
		for i := range x {
			vv, err := fromAny(x[i], depth+1)
			if err != nil {
				return Value{}, err
			}
			arr[i] = vv
		}
		return Array(arr), nil
	case []bool:
		arr := make([]Value, len(x))
		for i, b := range x {
			arr[i] = Bool(b)
		}
		return Array(arr), nil
	case []string:
		return Strings(x), nil
	case []int:
		return Ints(x), nil
	case []float64:
		return Floats(x), nil
	default:
		return Value{}, fmt.Errorf("unsupported metadata value type %T", v)
	}
}

func unsigned(x uint64) (Value, error) {
	if x > math.MaxInt64 {
		return Value{}, fmt.Errorf("metadata integer out of range: %d", x)
	}
	return Int(int64(x)), nil
}

// FromMap converts a map[string]any to a Document.
func FromMap(m map[string]any) (Document, error) {
	if m == nil {
		return nil, nil
	}
	doc := make(Document, len(m))
	for k, v := range m {
		val, err := FromAny(v)
		if err != nil {
			return nil, fmt.Errorf("metadata key %q: %w", k, err)
		}
		doc[k] = val
	}
	return doc, nil
}
