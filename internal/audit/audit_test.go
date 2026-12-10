package audit

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestPruneKeepsChainVerifiable(t *testing.T) {
	path := filepath.Join(t.TempDir(), "audit.jsonl")
	l, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	old := time.Now().Add(-400 * 24 * time.Hour).UTC()
	for i := 0; i < 5; i++ {
		l.Append(Record{Time: old.Add(time.Duration(i) * time.Minute).Format(time.RFC3339Nano), Team: "a", Outcome: "ok"})
	}
	for i := 0; i < 3; i++ {
		l.Append(Record{Team: "b", Outcome: "ok"})
	}
	n, err := l.Prune(time.Now().Add(-365 * 24 * time.Hour))
	if err != nil || n != 5 {
		t.Fatalf("prune: %d %v", n, err)
	}
	l.Append(Record{Team: "c", Outcome: "ok"}) // the log keeps working after pruning
	l.Flush()
	if got, err := VerifyFile(path); err != nil || got != 5 { // 3 kept + prune event + new record
		t.Fatalf("verify after prune: %d %v", got, err)
	}
	raw, _ := os.ReadFile(path)
	if !strings.Contains(string(raw), `"event":"retention_prune"`) || strings.Contains(string(raw), `"team":"a"`) {
		t.Fatalf("old records must be gone and the prune recorded:\n%s", raw)
	}
	// pruning again with nothing old is a no-op; deleting a kept line is still caught
	if n, _ := l.Prune(time.Now().Add(-365 * 24 * time.Hour)); n != 0 {
		t.Fatalf("second prune erased %d", n)
	}
	l.Close()
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	os.WriteFile(path, []byte(strings.Join(append(lines[:2], lines[3:]...), "\n")+"\n"), 0o640)
	if _, err := VerifyFile(path); err == nil {
		t.Fatal("deleting a record after the checkpoint must break the chain")
	}
}
