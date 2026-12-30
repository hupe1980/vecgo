package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLeafConstraints(t *testing.T) {
	for _, op := range []string{"pushq %rbp", "popq %rax", "stp x22, x21, [sp, #-0x20]!", "bl 0x40", "mov x28, x1", "movq %r14, %rbx", "callq 0x60"} {
		if !unsafeLeaf.MatchString(op) {
			t.Errorf("accepted %q", op)
		}
	}
	for _, op := range []string{"popcntq %rax, %rax", "b.le 0x18", "add x8, x2, #0x18"} {
		if unsafeLeaf.MatchString(op) {
			t.Errorf("rejected %q", op)
		}
	}
}

func TestSyncOutputs(t *testing.T) {
	dir, tmp := t.TempDir(), t.TempDir()
	write := func(dir, file, content string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, file), []byte(content), 0600); err != nil {
			t.Fatal(err)
		}
	}
	write(tmp, "kernel.s", "assembly")
	write(tmp, "kernel_stubs.go", "stub")
	if err := syncOutputs(dir, tmp, true); err == nil {
		t.Fatal("missing files passed verification")
	}
	if err := syncOutputs(dir, tmp, false); err != nil {
		t.Fatal(err)
	}
	if err := syncOutputs(dir, tmp, true); err != nil {
		t.Fatal(err)
	}
	write(dir, "kernel.s", "stale")
	write(dir, "kernel_stubs.go", "stale")
	write(dir, "obsolete.s", "orphan")
	err := syncOutputs(dir, tmp, true)
	for _, file := range []string{"kernel.s", "kernel_stubs.go", "obsolete.s"} {
		if err == nil || !strings.Contains(err.Error(), file) {
			t.Errorf("missing drift report for %s", file)
		}
	}
	if data, err := os.ReadFile(filepath.Join(dir, "kernel.s")); err != nil || string(data) != "stale" {
		t.Error("verification changed the working tree")
	}
}
