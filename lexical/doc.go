// Package lexical defines the keyword index used by hybrid search.
// Implement Index for a custom ranking or use lexical/bm25. Each database
// handle needs its own index, rebuilt from live records when opened.
package lexical
