// Package metadata defines typed record fields and predicates for vector search.
// A FilterSet is a conjunction. Every predicate requires its key to exist,
// including OpNotEqual. Numeric comparisons accept both integers and floats.
//
//	filter := metadata.NewFilterSet(
//		metadata.Filter{Key: "color", Operator: metadata.OpEqual, Value: metadata.String("red")},
//		metadata.Filter{Key: "price", Operator: metadata.OpLessThan, Value: metadata.Int(100)},
//	)
//
// NewFilterSet copies the operands. Reuse the set with vecgo.WithFilter
// for ranked searches or vecgo.WithScanFilter for a scan. OpIn compares the
// whole field to each alternative. An empty list of alternatives matches
// nothing. An empty set of conditions matches everything.
package metadata
