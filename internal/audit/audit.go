// Package audit writes a tamper-evident log of every AI request: who sent
// it, which model, what kinds of personal data were found and what was done
// about them. It never stores prompt text or personal data values.
//
// Each record includes the SHA-256 hash of the previous record, so editing,
// deleting or reordering any line breaks the chain from that point on, and
// Verify reports exactly where.
package audit

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"sync"
	"time"
)

type Record struct {
	Seq              int64          `json:"seq"`
	Time             string         `json:"time"`
	RequestID        string         `json:"request_id"`
	KeyID            string         `json:"key_id"`
	Team             string         `json:"team"`
	Model            string         `json:"model"`
	Provider         string         `json:"provider"`
	Stream           bool           `json:"stream"`
	Status           int            `json:"status"`
	Outcome          string         `json:"outcome"`
	PII              map[string]int `json:"pii,omitempty"` // detections per type, never values
	Redacted         int            `json:"redacted"`
	InjectionScore   float64        `json:"injection_score"`
	InjectionSignals []string       `json:"injection_signals,omitempty"`
	PromptTokens     int            `json:"prompt_tokens"`
	CompletionTokens int            `json:"completion_tokens"`
	CostUSD          float64        `json:"cost_usd"`
	LatencyMS        int64          `json:"latency_ms"`
	Cache            string         `json:"cache,omitempty"`        // "exact" or "semantic" when served from cache
	SavedUSD         float64        `json:"saved_usd,omitempty"`    // cost avoided by the cache
	RoutedModel      string         `json:"routed_model,omitempty"` // the model that actually answered
	Fallbacks        int            `json:"fallbacks,omitempty"`    // failed providers before success
	Flows            []FlowEvent    `json:"flows,omitempty"`        // data-flow rules that fired on tool calls
	Error            string         `json:"error,omitempty"`
	// Event marks non-request records: "checkpoint" (first line after old
	// records were erased under the retention policy), "retention_prune",
	// "lookup" (a data-principal lookup was run).
	Event    string         `json:"event,omitempty"`
	Detail   map[string]any `json:"detail,omitempty"`
	PrevHash string         `json:"prev_hash"`
	Hash     string         `json:"hash"`
}

const genesis = "0000000000000000000000000000000000000000000000000000000000000000"

func hashRecord(r Record) string {
	r.Hash = ""
	b, _ := json.Marshal(r) // struct field order and sorted map keys make this deterministic
	h := sha256.Sum256(append([]byte(r.PrevHash), b...))
	return hex.EncodeToString(h[:])
}

type Log struct {
	path     string
	mu       sync.Mutex
	f        *os.File
	w        *bufio.Writer
	seq      int64
	lastHash string
	done     chan struct{}
}

// Open appends to the log at path, continuing the existing chain.
func Open(path string) (*Log, error) {
	l := &Log{path: path, lastHash: genesis, done: make(chan struct{})}
	if f, err := os.Open(path); err == nil {
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 1<<20), 1<<24)
		for sc.Scan() {
			var r Record
			if json.Unmarshal(sc.Bytes(), &r) == nil {
				l.seq, l.lastHash = r.Seq, r.Hash
			}
		}
		f.Close()
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o640)
	if err != nil {
		return nil, err
	}
	l.f, l.w = f, bufio.NewWriterSize(f, 64*1024)
	go l.flusher()
	return l, nil
}

func (l *Log) flusher() {
	t := time.NewTicker(500 * time.Millisecond)
	defer t.Stop()
	for {
		select {
		case <-l.done:
			return
		case <-t.C:
			l.mu.Lock()
			l.w.Flush()
			l.f.Sync()
			l.mu.Unlock()
		}
	}
}

// Append chains and writes one record, returning it with Seq and Hash set.
func (l *Log) Append(r Record) (Record, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.appendLocked(r)
}

func (l *Log) appendLocked(r Record) (Record, error) {
	l.seq++
	r.Seq = l.seq
	if r.Time == "" {
		r.Time = time.Now().UTC().Format(time.RFC3339Nano)
	}
	r.PrevHash = l.lastHash
	r.Hash = hashRecord(r)
	b, err := json.Marshal(r)
	if err != nil {
		return r, err
	}
	if _, err := l.w.Write(append(b, '\n')); err != nil {
		return r, err
	}
	l.lastHash = r.Hash
	return r, nil
}

func (l *Log) Close() error {
	close(l.done)
	l.mu.Lock()
	defer l.mu.Unlock()
	l.w.Flush()
	l.f.Sync()
	return l.f.Close()
}

// Flush writes buffered records to disk now.
func (l *Log) Flush() error {
	l.mu.Lock()
	defer l.mu.Unlock()
	if err := l.w.Flush(); err != nil {
		return err
	}
	return l.f.Sync()
}

var ErrTampered = errors.New("audit log chain is broken")

// Verify checks the whole chain. It returns the number of valid records and,
// if the chain is broken, an error naming the first bad line.
func Verify(r io.Reader) (int64, error) {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	prev := genesis
	var n, line, wantSeq int64 = 0, 0, 1
	for sc.Scan() {
		line++
		var rec Record
		if err := json.Unmarshal(sc.Bytes(), &rec); err != nil {
			return n, fmt.Errorf("%w at line %d: not valid JSON", ErrTampered, line)
		}
		if line == 1 && rec.Event == "checkpoint" {
			// older records were erased under the retention policy; the chain
			// continues from the last erased record's hash (and the erasure
			// itself is recorded later in the chain as a retention_prune event)
			prev, wantSeq = rec.Hash, rec.Seq+1
			continue
		}
		if rec.PrevHash != prev {
			return n, fmt.Errorf("%w at line %d (seq %d): previous-hash mismatch (record deleted, inserted or reordered)", ErrTampered, line, rec.Seq)
		}
		if hashRecord(rec) != rec.Hash {
			return n, fmt.Errorf("%w at line %d (seq %d): content was modified", ErrTampered, line, rec.Seq)
		}
		if rec.Seq != wantSeq {
			return n, fmt.Errorf("%w at line %d: sequence number %d out of order", ErrTampered, line, rec.Seq)
		}
		prev = rec.Hash
		wantSeq++
		n++
	}
	return n, sc.Err()
}

func VerifyFile(path string) (int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	return Verify(f)
}

// FlowEvent records a data-flow rule firing on an agent's tool call: which
// tool, which kinds of personal data (never values) and what was done.
type FlowEvent struct {
	Tool   string   `json:"tool"`
	Types  []string `json:"types"`
	Action string   `json:"action"`
	Reason string   `json:"reason,omitempty"`
}

// Prune erases records older than before (retention), keeping the chain
// verifiable: the new file starts with a checkpoint holding the last erased
// record's seq and hash, and a retention_prune record is appended to the live
// chain, so the erasure itself cannot be hidden later. It refuses to prune a
// log whose chain is already broken.
func (l *Log) Prune(before time.Time) (int64, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if err := l.w.Flush(); err != nil {
		return 0, err
	}
	if _, err := VerifyFile(l.path); err != nil {
		return 0, fmt.Errorf("not pruning: %w", err)
	}
	raw, err := os.ReadFile(l.path)
	if err != nil {
		return 0, err
	}
	lines := splitLines(raw)
	var drop int
	var last Record
	var prevDropped int64
	for i, ln := range lines {
		var r Record
		if json.Unmarshal(ln, &r) != nil {
			break
		}
		if i == 0 && r.Event == "checkpoint" {
			if d, ok := r.Detail["erased_total"].(float64); ok {
				prevDropped = int64(d)
			}
			last, drop = r, 1
			continue
		}
		t, err := time.Parse(time.RFC3339Nano, r.Time)
		if err != nil || !t.Before(before) {
			break
		}
		last, drop = r, i+1
	}
	erased := int64(drop)
	if len(lines) > 0 {
		var first Record
		if json.Unmarshal(lines[0], &first) == nil && first.Event == "checkpoint" {
			erased-- // the old checkpoint is replaced, not counted
		}
	}
	if erased <= 0 {
		return 0, nil
	}
	cp := Record{Seq: last.Seq, Time: time.Now().UTC().Format(time.RFC3339Nano), Event: "checkpoint",
		Detail: map[string]any{"erased_before": before.UTC().Format(time.RFC3339), "erased_total": prevDropped + erased},
		Hash:   last.Hash}
	b, _ := json.Marshal(cp)
	tmp := l.path + ".tmp"
	out := append(b, '\n')
	for _, ln := range lines[drop:] {
		out = append(append(out, ln...), '\n')
	}
	if err := os.WriteFile(tmp, out, 0o640); err != nil {
		return 0, err
	}
	l.f.Close()
	if err := os.Rename(tmp, l.path); err != nil {
		return 0, err
	}
	f, err := os.OpenFile(l.path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o640)
	if err != nil {
		return 0, err
	}
	l.f, l.w = f, bufio.NewWriterSize(f, 64*1024)
	_, err = l.appendLocked(Record{Event: "retention_prune", Outcome: "ok",
		Detail: map[string]any{"erased": erased, "before": before.UTC().Format(time.RFC3339), "checkpoint_seq": last.Seq}})
	if err == nil {
		err = l.w.Flush()
	}
	return erased, err
}

func splitLines(b []byte) [][]byte {
	var out [][]byte
	for len(b) > 0 {
		i := 0
		for i < len(b) && b[i] != '\n' {
			i++
		}
		if i > 0 {
			out = append(out, b[:i])
		}
		if i == len(b) {
			break
		}
		b = b[i+1:]
	}
	return out
}
