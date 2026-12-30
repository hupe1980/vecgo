// Package bm25 ranks text in memory using BM25 with k1 = 1.2 and b = 0.75.
// Tokens are lowercased and split on Unicode whitespace. Punctuation stays
// attached. Blank documents are excluded. Repeated query terms add weight.
// SearchFiltered checks eligible matches before they enter the top k.
// Create a fresh index with New for each vecgo.WithLexicalIndex call.
package bm25
