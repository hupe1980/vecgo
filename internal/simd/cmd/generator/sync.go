package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// Generate the complete set before updating any file. The Linux target gives
// both hosts the same ELF layout and symbol spelling.
func generateAll(dir string, verify bool) error {
	sources, err := filepath.Glob(filepath.Join(dir, "src", "*.c"))
	if err != nil {
		return err
	}
	if len(sources) == 0 {
		return fmt.Errorf("no SIMD sources in %s", dir)
	}
	tmp, err := os.MkdirTemp("", "vecgo-simd-*")
	if err != nil {
		return err
	}
	defer func() { _ = os.RemoveAll(tmp) }()
	for _, src := range sources {
		var target string
		switch {
		case strings.HasSuffix(src, "_neon.c"), strings.HasSuffix(src, "_sve2.c"):
			target = archARM64
		case strings.HasSuffix(src, "_avx2.c"), strings.HasSuffix(src, "_avx512.c"):
			target = archAMD64
		default:
			return fmt.Errorf("unknown SIMD target for %s", src)
		}
		g := Generator{SourcePath: src, OutputDir: tmp, Arch: target, OS: "linux", OptLevel: "3", EmitGoStubs: true}
		if err := g.Generate(); err != nil {
			return fmt.Errorf("%s: %w", src, err)
		}
	}
	if err := syncOutputs(dir, tmp, verify); err != nil {
		return err
	}
	fmt.Printf("%d SIMD sources and %d generated files in sync\n", len(sources), 2*len(sources))
	return nil
}

func syncOutputs(dir, tmp string, verify bool) error {
	root, err := os.OpenRoot(dir)
	if err != nil {
		return err
	}
	defer root.Close()
	files, err := os.ReadDir(tmp)
	if err != nil {
		return err
	}
	var drift []string
	for _, entry := range files {
		name := entry.Name()
		dst := filepath.Join(dir, name)
		generated, err := os.ReadFile(filepath.Join(tmp, name))
		if err != nil {
			return err
		}
		current, err := root.ReadFile(name)
		if err != nil && !os.IsNotExist(err) {
			return err
		}
		if bytes.Equal(current, generated) {
			continue
		}
		if verify {
			drift = append(drift, dst)
			continue
		}
		if err := root.WriteFile(name, generated, 0600); err != nil {
			return err
		}
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return err
	}
	for _, entry := range entries {
		name := entry.Name()
		if !strings.HasSuffix(name, ".s") && !strings.HasSuffix(name, "_stubs.go") {
			continue
		}
		if _, err := os.Stat(filepath.Join(tmp, name)); os.IsNotExist(err) {
			drift = append(drift, "orphan: "+name)
		} else if err != nil {
			return err
		}
	}
	if len(drift) > 0 {
		return fmt.Errorf("SIMD generation mismatch (regenerate and remove orphaned files):\n%s", strings.Join(drift, "\n"))
	}
	return nil
}
