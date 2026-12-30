package metadata

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
)

// MatchesBinary checks if the provided binary encoded metadata matches all filters in the set.
// This avoids full unmarshalling of the metadata document.
func (fs *FilterSet) MatchesBinary(data []byte) (bool, error) {
	if err := fs.Validate(); err != nil {
		return false, err
	}
	if len(data) == 0 {
		return false, errors.New("empty data")
	}

	count, n := binary.Uvarint(data)
	if n <= 0 {
		return false, errors.New("invalid metadata length")
	}
	data = data[n:]
	if count > uint64(len(data)/2) {
		return false, errShortBuffer
	}
	// Common small documents need no map or key allocations.
	var small [8][]byte
	var seen map[string]bool
	if count > uint64(len(small)) {
		seen = make(map[string]bool)
	}
	matched, ok := 0, true
	for i := range count {
		kLen, n := binary.Uvarint(data)
		if n <= 0 {
			return false, errors.New("invalid key length")
		}
		data = data[n:]
		if uint64(len(data)) < kLen {
			return false, errors.New("short buffer for key")
		}

		key := data[:kLen]
		data = data[kLen:]
		if seen == nil {
			for _, prior := range small[:i] {
				if bytes.Equal(key, prior) {
					return false, errInvalidLength
				}
			}
			small[i] = key
		} else {
			if seen[string(key)] {
				return false, errInvalidLength
			}
			seen[string(key)] = true
		}
		// Check against filters
		var value Value
		var read int
		for j := range fs.Len() {
			f := &fs.terms[j]
			if string(key) != f.Key {
				continue
			}
			if read == 0 {
				var err error
				value, read, err = parseValueN(data)
				if err != nil {
					return false, err
				}
			}
			ok = ok && f.matches(value)
			matched++
		}
		if read > 0 {
			data = data[read:]
		} else {
			remaining, err := skipValue(data)
			if err != nil {
				return false, err
			}
			data = remaining
		}
	}

	if len(data) != 0 {
		return false, errInvalidLength
	}
	return ok && matched == fs.Len(), nil
}

func skipValue(data []byte) ([]byte, error) { return skipNested(data, 0) }
func skipNested(data []byte, depth int) ([]byte, error) {
	if len(data) == 0 {
		return nil, errors.New("short buffer for value kind")
	}
	kind := Kind(data[0])
	data = data[1:]

	switch kind {
	case KindNull:
		// No payload
	case KindInt:
		_, n := binary.Varint(data)
		if n <= 0 {
			return nil, errors.New("invalid int value")
		}
		data = data[n:]
	case KindFloat:
		if len(data) < 8 {
			return nil, errors.New("short buffer for float")
		}
		if f := math.Float64frombits(binary.LittleEndian.Uint64(data)); math.IsInf(f, 0) || math.IsNaN(f) {
			return nil, errInvalidLength
		}
		data = data[8:]
	case KindString:
		sLen, n := binary.Uvarint(data)
		if n <= 0 {
			return nil, errors.New("invalid string length")
		}
		data = data[n:]
		if uint64(len(data)) < sLen {
			return nil, errors.New("short buffer for string")
		}
		data = data[sLen:]
	case KindBool:
		if len(data) == 0 {
			return nil, errors.New("short buffer for bool")
		}
		if data[0] > 1 {
			return nil, errInvalidLength
		}
		data = data[1:]
	case KindArray:
		aLen, n := binary.Uvarint(data)
		if n <= 0 {
			return nil, errors.New("invalid array length")
		}
		data = data[n:]
		if depth >= maxDepth || aLen > uint64(len(data)) {
			return nil, errInvalidLength
		}
		for i := uint64(0); i < aLen; i++ {
			remaining, err := skipNested(data, depth+1)
			if err != nil {
				return nil, err
			}
			data = remaining
		}
	default:
		return nil, errors.New("unknown metadata kind")
	}
	return data, nil
}
