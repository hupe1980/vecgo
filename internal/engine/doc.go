// Package engine coordinates visibility, retrieval and publication for vecgo.
//
// A writer serves its active table and published segments together. A commit
// stages new objects before replacing CURRENT. Reopening derives live IDs
// from the selected version. Only explicit vacuum reclaims retired versions.
// The host coordinates a single writer per directory or object prefix.
package engine
