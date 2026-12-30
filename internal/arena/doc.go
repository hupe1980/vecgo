// Package arena allocates memory in chunks with a shared lifetime.
// Release an arena only after all users of its slices have finished.
package arena
