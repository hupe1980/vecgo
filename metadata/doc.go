// Package metadata defines typed record fields and predicates for vector search.
// A FilterSet is a conjunction. Every predicate requires its key to exist,
// including OpNotEqual. Numeric comparisons accept both integers and floats.
//
//	filter := metadata.NewFilterSet(
//		metadata.Filter{Key: "color", Operator: metadata.OpEqual, Value: metadata.String("red")},
//		metadata.Filter{Key: "price", Operator: metadata.OpLessThan, Value: metadata.Int(100)},
//	)
//
// Pass the set to vecgo.WithFilter for vector or hybrid search.
package metadata
