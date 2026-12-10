package pii

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"sync/atomic"
	"time"
)

// HTTPDetector calls the ML detector service (ml/serve.py) for entities that
// patterns cannot catch: personal names and postal addresses.
//
// If the service is slow or down, FailOpen=true lets the request continue
// with rule-based detection only (and counts the failure); FailOpen=false
// makes Detect return a sentinel entity that blocks the request instead.
type HTTPDetector struct {
	URL      string
	Mode     string // detector-service mode, e.g. "balanced" or "high_recall" ("" = service default)
	Timeout  time.Duration
	MinScore float64
	FailOpen bool
	Client   *http.Client
	Failures atomic.Int64
	// Health is shared by all mode copies (WithMode), so the gateway can
	// report whether names and addresses are currently being detected.
	Health *MLHealth
}

// MLHealth tracks the detector's recent calls. With fail-open, a stopped
// detector lets names through silently; this is what makes it visible
// (dashboard banner, pahara_ml_detector_up metric, rate-limited log).
type MLHealth struct {
	failures, failOpen     atomic.Int64
	lastOK, lastFail       atomic.Int64 // unix nanoseconds
	lastLog, suppressedLog atomic.Int64
	lastErr                atomic.Value // string
}

// Up reports whether the most recent call succeeded (true before any call).
func (h *MLHealth) Up() bool { return h.lastFail.Load() <= h.lastOK.Load() }

// Status is a snapshot for the admin API.
func (h *MLHealth) Status() map[string]any {
	st := map[string]any{"up": h.Up(), "failures": h.failures.Load(), "fail_open_requests": h.failOpen.Load()}
	if t := h.lastFail.Load(); t > 0 {
		st["last_failure"] = time.Unix(0, t).UTC().Format(time.RFC3339)
		st["last_error"], _ = h.lastErr.Load().(string)
	}
	if t := h.lastOK.Load(); t > 0 {
		st["last_success"] = time.Unix(0, t).UTC().Format(time.RFC3339)
	}
	return st
}

func (h *MLHealth) FailOpenRequests() int64 { return h.failOpen.Load() }

func (h *MLHealth) fail(err error, failOpen bool) {
	now := time.Now().UnixNano()
	h.failures.Add(1)
	if failOpen {
		h.failOpen.Add(1)
	}
	h.lastFail.Store(now)
	h.lastErr.Store(err.Error())
	// log the first failure, then at most every 30 s with a count
	if last := h.lastLog.Load(); now-last < int64(30*time.Second) {
		h.suppressedLog.Add(1)
		return
	}
	h.lastLog.Store(now)
	more := h.suppressedLog.Swap(0)
	mode := "requests are BLOCKED (fail-closed)"
	if failOpen {
		mode = "names and addresses are NOT being redacted (fail-open)"
	}
	log.Printf("WARNING ml detector unavailable: %v; %s (%d more failures since last warning)", err, mode, more)
}

func NewHTTPDetector(url string, timeout time.Duration, minScore float64, failOpen bool) *HTTPDetector {
	if timeout == 0 {
		timeout = 500 * time.Millisecond
	}
	if minScore == 0 {
		minScore = 0.5
	}
	return &HTTPDetector{URL: url, Timeout: timeout, MinScore: minScore, FailOpen: failOpen,
		Client: &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: 64}}, Health: &MLHealth{}}
}

// Unavailable is the type of the sentinel entity used when the ML detector
// fails and the policy is fail-closed. Block it in the policy.
const Unavailable Type = "DETECTOR_UNAVAILABLE"

type mlEntity struct {
	Type  string  `json:"type"`
	Start int     `json:"start"`
	End   int     `json:"end"`
	Score float64 `json:"score"`
}

func (d *HTTPDetector) Detect(text string) []Entity {
	if len(text) < 2 {
		return nil
	}
	ents, err := d.call(text)
	if d.Health == nil {
		d.Health = &MLHealth{}
	}
	if err != nil {
		d.Failures.Add(1)
		d.Health.fail(err, d.FailOpen)
		if d.FailOpen {
			return nil
		}
		return []Entity{{Type: Unavailable, Start: 0, End: 0, Score: 1}}
	}
	d.Health.lastOK.Store(time.Now().UnixNano())
	return ents
}

func (d *HTTPDetector) call(text string) ([]Entity, error) {
	req0 := map[string]any{"text": text}
	if d.Mode != "" {
		req0["mode"] = d.Mode
	}
	body, _ := json.Marshal(req0)
	ctx, cancel := context.WithTimeout(context.Background(), d.Timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, d.URL+"/detect", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := d.Client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("status %d", resp.StatusCode)
	}
	var out struct {
		Entities []mlEntity `json:"entities"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, err
	}
	ents := make([]Entity, 0, len(out.Entities))
	for _, e := range out.Entities {
		if e.Start < 0 || e.End > len(text) || e.Start >= e.End {
			continue // never trust offsets blindly
		}
		ents = append(ents, Entity{Type: Type(e.Type), Start: e.Start, End: e.End, Value: text[e.Start:e.End], Score: e.Score})
	}
	return ents, nil
}

// WithMode returns a copy of the detector that asks the service for another mode.
func (d *HTTPDetector) WithMode(mode string) *HTTPDetector {
	return &HTTPDetector{URL: d.URL, Mode: mode, Timeout: d.Timeout, MinScore: d.MinScore, FailOpen: d.FailOpen,
		Client: d.Client, Health: d.Health}
}
