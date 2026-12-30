# Hybrid retrieval for a prompt

Run `go run ./examples/rag` from the repository root. The example uses small hand-written embeddings and the local BM25 index. A history filter excludes the astronomy record from both rankings, even though its text contains “Moon”.

The vector alone favors the orbit record. BM25 finds “Moon” in the Apollo record, so fusion puts Apollo first. The output pairs each excerpt with a source ID for citations. The example runs offline.

Configure `WithLexicalIndex(bm25.New(), "text")` at each open. The field stores searchable strings. The engine rebuilds the text index when opening a published version.
