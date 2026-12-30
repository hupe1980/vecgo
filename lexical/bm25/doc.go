// Package bm25 ranks text in memory using BM25 with k1 = 1.2 and b = 0.75.
// It lowercases whitespace-delimited tokens and preserves punctuation.
// SearchFiltered checks eligible matches before they enter the top k.
// Create a fresh index with New for each vecgo.WithLexicalIndex call.
package bm25
