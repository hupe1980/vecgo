package metadata

import (
	"fmt"
	"math"
	"unique"
)

// FieldType defines the data type of a metadata field.
type FieldType uint8

const (
	FieldTypeAny FieldType = iota
	FieldTypeInt
	FieldTypeFloat
	FieldTypeString
	FieldTypeBool
	FieldTypeArray
)

// String returns the string representation of the FieldType.
func (t FieldType) String() string {
	switch t {
	case FieldTypeAny:
		return "Any"
	case FieldTypeInt:
		return "Int"
	case FieldTypeFloat:
		return "Float"
	case FieldTypeString:
		return "String"
	case FieldTypeBool:
		return "Bool"
	case FieldTypeArray:
		return "Array"
	default:
		return "Unknown"
	}
}

// Schema defines the expected structure of metadata.
type Schema map[string]FieldType

// Validate checks if the given metadata document conforms to the schema.
func (s Schema) Validate(doc Document) error {
	for k, v := range doc {
		if err := v.validate(0); err != nil {
			return fmt.Errorf("field %q: %w", k, err)
		}
		expectedType, ok := s[k]
		if !ok {
			continue
		}

		if !checkKind(v.Kind, expectedType) {
			return fmt.Errorf("field %q has invalid type %s, expected %s", k, v.Kind, expectedType)
		}
	}
	return nil
}

// ValidateMap checks if the given metadata map conforms to the schema.
// This is useful for validating untyped input (e.g. from JSON) before conversion.
func (s Schema) ValidateMap(md map[string]any) error {
	doc, err := FromMap(md)
	if err != nil {
		return err
	}
	return s.Validate(doc)
}

const maxDepth = 64

func (v Value) validate(depth int) error {
	if v.Kind != KindInt && v.I64 != 0 || v.Kind != KindFloat && v.F64 != 0 || v.Kind != KindBool && v.B || v.Kind != KindString && v.s != (unique.Handle[string]{}) {
		return fmt.Errorf("unexpected scalar data for %s", v.Kind)
	}
	if v.Kind != KindArray && len(v.A) != 0 {
		return fmt.Errorf("unexpected array elements for %s", v.Kind)
	}
	switch v.Kind {
	case KindNull, KindInt, KindBool:
	case KindFloat:
		if math.IsNaN(v.F64) || math.IsInf(v.F64, 0) {
			return fmt.Errorf("nonfinite float")
		}
	case KindString:
		if v.s == (unique.Handle[string]{}) {
			return fmt.Errorf("invalid string handle")
		}
	case KindArray:
		if depth >= maxDepth {
			return errInvalidLength
		}
		for i, item := range v.A {
			if err := item.validate(depth + 1); err != nil {
				return fmt.Errorf("element %d: %w", i, err)
			}
		}
	default:
		return errUnknownKind
	}
	return nil
}

// Validate checks the predicates before evaluating them against records.
func (fs *FilterSet) Validate() error {
	if fs == nil {
		return nil
	}
	for _, f := range fs.Filters {
		switch f.Operator {
		case OpEqual, OpNotEqual:
		case OpGreaterThan, OpGreaterEqual, OpLessThan, OpLessEqual:
			if !isNumber(f.Value) {
				return fmt.Errorf("field %q: range requires a number", f.Key)
			}
		case OpContains:
			if f.Value.Kind != KindString {
				return fmt.Errorf("field %q: contains requires a string", f.Key)
			}
		case OpIn:
			if f.Value.Kind != KindArray {
				return fmt.Errorf("field %q: in requires an array", f.Key)
			}
		default:
			return fmt.Errorf("field %q: unknown operator %q", f.Key, f.Operator)
		}
		if err := f.Value.validate(0); err != nil {
			return fmt.Errorf("field %q: %w", f.Key, err)
		}
	}
	return nil
}

func checkKind(k Kind, expected FieldType) bool {
	if k == KindNull {
		return true
	}
	switch expected {
	case FieldTypeAny:
		return true
	case FieldTypeInt:
		return k == KindInt
	case FieldTypeFloat:
		return k == KindFloat || k == KindInt // Allow upgrading Int to Float
	case FieldTypeString:
		return k == KindString
	case FieldTypeBool:
		return k == KindBool
	case FieldTypeArray:
		return k == KindArray
	}
	return false
}
