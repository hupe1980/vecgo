# Hybrid retrieval for a prompt

Run `go run ./examples/rag` from the repository root. The example uses small hand-written embeddings and the local BM25 index. A history filter excludes the astronomy record from both rankings, even though its text contains “Moon”.

The output contains two source IDs and their text. A host application can use those excerpts as context and preserve the IDs for citations. Use the same embedding model for your own documents and questions. This example makes no model or network calls.

Configure `WithLexicalIndex(bm25.New(), "text")` at each open. The field stores searchable strings. The engine rebuilds the text index when opening a published version.
