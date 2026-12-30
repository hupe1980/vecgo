// Package manifest encodes published database versions.
//
// Each checksummed manifest identifies immutable segments, their deleted
// physical rows, the vector dimension and metric, and allocation watermarks.
// CURRENT names the published head. A higher numbered file may be staging
// debris and cannot serve as a recovery point. See CurrentVersion for the
// binary format accepted on open.
package manifest
