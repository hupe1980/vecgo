package vecgo_test

import (
	"os"
	"strings"
	"testing"
)

// The example is compiled by go test ./... and copied verbatim into both quickstarts.
func TestPublishedExample(t *testing.T) {
	src, err := os.ReadFile("examples/basic/main.go")
	if err != nil {
		t.Fatal(err)
	}
	_, program, _ := strings.Cut(string(src), "\n")
	for _, file := range []string{"README.md", "site/content/quickstart.md"} {
		body, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(string(body), "\x60\x60\x60go\n"+program+"\x60\x60\x60") {
			t.Errorf("sync %s with examples/basic/main.go", file)
		}
	}
}
