package metadata

import (
	"encoding/binary"
	"errors"
)

// MatchesBinary checks if the provided binary encoded metadata matches all filters in the set.
// This avoids full unmarshalling of the metadata document.
func (fs *FilterSet) MatchesBinary(data []byte) (bool, error) {
	if len(fs.Filters) == 0 {
		return true, nil
	}
	if len(data) == 0 {
		return false, errors.New("empty data")
	}

	count, n := binary.Uvarint(data)
	if n <= 0 {
		return false, errors.New("invalid metadata length")
	}
	data = data[n:]
	matchedCount := 0
	targetCount := len(fs.Filters)

	for i := uint64(0); i < count; i++ {
		// Stop early if we matched everything
		if matchedCount == targetCount {
			return true, nil
		}

		// Read Key
		kLen, n := binary.Uvarint(data)
		if n <= 0 {
			return false, errors.New("invalid key length")
		}
		data = data[n:]
		if uint64(len(data)) < kLen {
			return false, errors.New("short buffer for key")
		}

		// Check key presence without allocating string if possible?
		// We still need to compare bytes.
		keyBytes := data[:kLen]
		data = data[kLen:]

		// Check against filters
		var value Value
		var read int
		for j := range fs.Filters {
			f := &fs.Filters[j]
			if string(keyBytes) != f.Key {
				continue
			}
			if read == 0 {
				var err error
				value, read, err = parseValueN(data)
				if err != nil {
					return false, err
				}
			}
			if !f.MatchesValue(value) {
				return false, nil
			}
			matchedCount++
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

	// Did we find all required keys?
	return matchedCount == targetCount, nil
}

func skipValue(data []byte) ([]byte, error) {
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
		data = data[1:]
	case KindArray:
		aLen, n := binary.Uvarint(data)
		if n <= 0 {
			return nil, errors.New("invalid array length")
		}
		data = data[n:]
		for i := uint64(0); i < aLen; i++ {
			remaining, err := skipValue(data)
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
