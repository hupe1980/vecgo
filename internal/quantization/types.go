package quantization

// Type represents the type of quantization method.
type Type int

const (
	TypeNone Type = iota
	TypePQ
	_ // Retired OPQ slot.
	TypeSQ8
	_ // Retired BQ slot.
	TypeSignNorm
	TypeINT4
)

// String returns the string representation of the quantization type.
func (t Type) String() string {
	switch t {
	case TypeNone:
		return "None"
	case TypePQ:
		return "PQ"
	case TypeSQ8:
		return "SQ8"
	case TypeSignNorm:
		return "SignNorm"
	case TypeINT4:
		return "INT4"
	default:
		return "Unknown"
	}
}
