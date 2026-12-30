package vecgo_test

import (
	"os"
	"strings"
	"testing"
)

// The example is compiled by go test ./... and copied verbatim into both quickstarts.
func TestPublishedExample(t *testing.T) {
	read := func(file string) string {
		t.Helper()
		data, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		return strings.ReplaceAll(string(data), "\r\n", "\n")
	}
	_, program, _ := strings.Cut(read("examples/basic/main.go"), "\n")
	for _, file := range []string{"README.md", "site/content/quickstart.md"} {
		if !strings.Contains(read(file), "```go\n"+program+"```") {
			t.Errorf("sync %s with examples/basic/main.go", file)
		}
	}
}
