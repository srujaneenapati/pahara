// Package usage records token usage and cost per API key in SQLite and
// enforces monthly budgets.
package usage

import (
	"database/sql"
	"fmt"
	"log"
	"sync"
	"time"

	_ "modernc.org/sqlite" // pure-Go SQLite, no cgo
)

// Ledger writes usage rows in the background in batches (one transaction
// per batch), so recording usage adds no latency to requests. Budget checks
// read an in-memory counter that is updated synchronously.
type Ledger struct {
	db    *sql.DB
	mu    sync.Mutex
	spent map[string]float64 // keyID|month -> USD, cached so budget checks are free
	queue chan row
	done  chan struct{}
}

type row struct {
	ts, month string
	e         Entry
	flushed   chan struct{} // non-nil for Flush requests
}

func month(t time.Time) string { return t.UTC().Format("2006-01") }

func Open(path string) (*Ledger, error) {
	db, err := sql.Open("sqlite", path+"?_pragma=journal_mode(WAL)&_pragma=busy_timeout(5000)")
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(1) // SQLite allows one writer; serialize to avoid SQLITE_BUSY
	_, err = db.Exec(`CREATE TABLE IF NOT EXISTS usage (
		id INTEGER PRIMARY KEY AUTOINCREMENT,
		ts TEXT NOT NULL, month TEXT NOT NULL,
		request_id TEXT, key_id TEXT NOT NULL, team TEXT NOT NULL, model TEXT NOT NULL,
		prompt_tokens INTEGER, completion_tokens INTEGER, cost_usd REAL, cache_hit INTEGER DEFAULT 0);
		CREATE INDEX IF NOT EXISTS usage_month ON usage(month);
		CREATE INDEX IF NOT EXISTS usage_key_month ON usage(key_id, month);
		CREATE INDEX IF NOT EXISTS usage_team_month ON usage(team, month);`)
	if err != nil {
		return nil, err
	}
	// Columns added after the first release; ALTER fails harmlessly if present.
	for _, col := range []string{"cache TEXT DEFAULT ''", "saved_usd REAL DEFAULT 0", "routed_model TEXT DEFAULT ''",
		"outcome TEXT DEFAULT 'ok'", "pii INTEGER DEFAULT 0", "latency_ms INTEGER DEFAULT 0", "day TEXT DEFAULT ''"} {
		db.Exec("ALTER TABLE usage ADD COLUMN " + col)
	}
	db.Exec("CREATE INDEX IF NOT EXISTS usage_day ON usage(day)")
	// Keyed fingerprints (HMAC) of identifiers seen in requests, so a
	// data-principal request ("which requests involved my PAN?") can be
	// answered without storing any identifier itself.
	db.Exec(`CREATE TABLE IF NOT EXISTS fingerprints (ts TEXT NOT NULL, request_id TEXT NOT NULL, team TEXT NOT NULL,
		type TEXT NOT NULL, fp TEXT NOT NULL)`)
	db.Exec("CREATE INDEX IF NOT EXISTS fingerprints_fp ON fingerprints(fp)")
	l := &Ledger{db: db, spent: map[string]float64{}, queue: make(chan row, 8192), done: make(chan struct{})}
	rows, err := db.Query(`SELECT key_id, month, SUM(cost_usd) FROM usage WHERE month = ? GROUP BY key_id, month`, month(time.Now()))
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	for rows.Next() {
		var k, m string
		var c float64
		if err := rows.Scan(&k, &m, &c); err != nil {
			return nil, err
		}
		l.spent[k+"|"+m] = c
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	go l.writer()
	return l, nil
}

func (l *Ledger) writer() {
	defer close(l.done)
	batch := make([]row, 0, 512)
	tick := time.NewTicker(100 * time.Millisecond)
	defer tick.Stop()
	write := func() {
		if len(batch) == 0 {
			return
		}
		tx, err := l.db.Begin()
		if err == nil {
			stmt, _ := tx.Prepare(`INSERT INTO usage (ts, month, day, request_id, key_id, team, model, prompt_tokens,
				completion_tokens, cost_usd, cache, saved_usd, routed_model, outcome, pii, latency_ms, cache_hit)
				VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`)
			for _, r := range batch {
				if r.flushed != nil {
					continue
				}
				hit := 0
				if r.e.Cache != "" {
					hit = 1
				}
				stmt.Exec(r.ts, r.month, r.ts[:10], r.e.RequestID, r.e.KeyID, r.e.Team, r.e.Model, r.e.PromptTokens,
					r.e.CompletionTokens, r.e.CostUSD, r.e.Cache, r.e.SavedUSD, r.e.RoutedModel, r.e.Outcome, r.e.PII,
					r.e.LatencyMS, hit)
			}
			stmt.Close()
			if err = tx.Commit(); err != nil {
				log.Printf("usage: batch commit failed: %v", err)
			}
		} else {
			log.Printf("usage: begin failed: %v", err)
		}
		for _, r := range batch {
			if r.flushed != nil {
				close(r.flushed)
			}
		}
		batch = batch[:0]
	}
	for {
		select {
		case r, ok := <-l.queue:
			if !ok {
				write()
				return
			}
			batch = append(batch, r)
			if r.flushed != nil || len(batch) >= 512 {
				write()
			}
		case <-tick.C:
			write()
		}
	}
}

// Flush blocks until every queued row is in the database.
func (l *Ledger) Flush() {
	ch := make(chan struct{})
	l.queue <- row{flushed: ch}
	<-ch
}

type Entry struct {
	RequestID        string
	KeyID, Team      string
	Model            string // what the client asked for (a model or a route)
	PromptTokens     int
	CompletionTokens int
	CostUSD          float64
	Cache            string  // "", "exact", "semantic"
	SavedUSD         float64 // cost avoided by a cache hit
	RoutedModel      string  // the concrete model that answered
	Outcome          string
	PII              int
	LatencyMS        int64
}

func (l *Ledger) Record(e Entry) error {
	now := time.Now()
	m := month(now)
	l.mu.Lock()
	l.spent[e.KeyID+"|"+m] += e.CostUSD
	l.mu.Unlock()
	l.queue <- row{ts: now.UTC().Format(time.RFC3339Nano), month: m, e: e}
	return nil
}

// Spent returns this month's spend for a key.
func (l *Ledger) Spent(keyID string) float64 {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.spent[keyID+"|"+month(time.Now())]
}

type Row struct {
	Team             string  `json:"team"`
	Model            string  `json:"model"`
	Requests         int     `json:"requests"`
	PromptTokens     int     `json:"prompt_tokens"`
	CompletionTokens int     `json:"completion_tokens"`
	CostUSD          float64 `json:"cost_usd"`
}

// Summary returns spend per team and model for a month ("2006-01"; "" = now).
func (l *Ledger) Summary(m string) ([]Row, error) {
	if m == "" {
		m = month(time.Now())
	}
	l.Flush()
	rows, err := l.db.Query(`SELECT team, model, COUNT(*), SUM(prompt_tokens), SUM(completion_tokens), SUM(cost_usd)
		FROM usage WHERE month = ? GROUP BY team, model ORDER BY SUM(cost_usd) DESC`, m)
	if err != nil {
		return nil, fmt.Errorf("summary: %w", err)
	}
	defer rows.Close()
	var out []Row
	for rows.Next() {
		var r Row
		if err := rows.Scan(&r.Team, &r.Model, &r.Requests, &r.PromptTokens, &r.CompletionTokens, &r.CostUSD); err != nil {
			return nil, err
		}
		out = append(out, r)
	}
	return out, rows.Err()
}

func (l *Ledger) Close() error {
	close(l.queue)
	<-l.done
	return l.db.Close()
}

// Stats is the dashboard summary for the last `days` days.
type Stats struct {
	Days     int        `json:"days"`
	Totals   StatTotals `json:"totals"`
	ByDay    []StatRow  `json:"by_day"`
	ByTeam   []StatRow  `json:"by_team"`
	ByModel  []StatRow  `json:"by_model"`
	Outcomes []StatRow  `json:"outcomes"`
}

type StatTotals struct {
	Requests     int     `json:"requests"`
	CostUSD      float64 `json:"cost_usd"`
	SavedUSD     float64 `json:"saved_usd"`
	ExactHits    int     `json:"exact_hits"`
	SemanticHits int     `json:"semantic_hits"`
	Blocked      int     `json:"blocked"`
	PII          int     `json:"pii_detections"`
	AvgLatencyMS float64 `json:"avg_latency_ms"`
	PromptTokens int     `json:"prompt_tokens"`
	OutputTokens int     `json:"completion_tokens"`
}

type StatRow struct {
	Key      string  `json:"key"`
	Requests int     `json:"requests"`
	CostUSD  float64 `json:"cost_usd"`
	SavedUSD float64 `json:"saved_usd"`
	Hits     int     `json:"cache_hits"`
}

func (l *Ledger) Stats(days int) (*Stats, error) {
	if days <= 0 {
		days = 30
	}
	l.Flush()
	since := time.Now().UTC().AddDate(0, 0, -days+1).Format("2006-01-02")
	st := &Stats{Days: days}
	err := l.db.QueryRow(`SELECT COUNT(*), COALESCE(SUM(cost_usd),0), COALESCE(SUM(saved_usd),0),
		COALESCE(SUM(cache='exact'),0), COALESCE(SUM(cache='semantic'),0), COALESCE(SUM(outcome LIKE 'blocked%'),0),
		COALESCE(SUM(pii),0), COALESCE(AVG(latency_ms),0), COALESCE(SUM(prompt_tokens),0), COALESCE(SUM(completion_tokens),0)
		FROM usage WHERE day >= ?`, since).Scan(&st.Totals.Requests, &st.Totals.CostUSD, &st.Totals.SavedUSD,
		&st.Totals.ExactHits, &st.Totals.SemanticHits, &st.Totals.Blocked, &st.Totals.PII, &st.Totals.AvgLatencyMS,
		&st.Totals.PromptTokens, &st.Totals.OutputTokens)
	if err != nil {
		return nil, err
	}
	group := func(col string) ([]StatRow, error) {
		rows, err := l.db.Query(`SELECT COALESCE(NULLIF(`+col+`,''),'-'), COUNT(*), COALESCE(SUM(cost_usd),0),
			COALESCE(SUM(saved_usd),0), COALESCE(SUM(cache<>''),0) FROM usage WHERE day >= ? GROUP BY 1 ORDER BY 1`, since)
		if err != nil {
			return nil, err
		}
		defer rows.Close()
		var out []StatRow
		for rows.Next() {
			var r StatRow
			if err := rows.Scan(&r.Key, &r.Requests, &r.CostUSD, &r.SavedUSD, &r.Hits); err != nil {
				return nil, err
			}
			out = append(out, r)
		}
		return out, rows.Err()
	}
	if st.ByDay, err = group("day"); err != nil {
		return nil, err
	}
	if st.ByTeam, err = group("team"); err != nil {
		return nil, err
	}
	if st.ByModel, err = group("routed_model"); err != nil {
		return nil, err
	}
	if st.Outcomes, err = group("outcome"); err != nil {
		return nil, err
	}
	return st, nil
}

// Fingerprint is a keyed hash of one identifier in one request.
type Fingerprint struct {
	Type, FP string
}

// RecordFingerprints stores identifier fingerprints for a request.
func (l *Ledger) RecordFingerprints(requestID, team string, fps []Fingerprint) error {
	if len(fps) == 0 {
		return nil
	}
	tx, err := l.db.Begin()
	if err != nil {
		return err
	}
	ts := time.Now().UTC().Format(time.RFC3339Nano)
	for _, f := range fps {
		if _, err := tx.Exec(`INSERT INTO fingerprints (ts, request_id, team, type, fp) VALUES (?, ?, ?, ?, ?)`,
			ts, requestID, team, f.Type, f.FP); err != nil {
			tx.Rollback()
			return err
		}
	}
	return tx.Commit()
}

type LookupMatch struct {
	Time      string `json:"time"`
	RequestID string `json:"request_id"`
	Team      string `json:"team"`
	Type      string `json:"type"`
}

func (l *Ledger) Lookup(fp string) ([]LookupMatch, error) {
	rows, err := l.db.Query(`SELECT ts, request_id, team, type FROM fingerprints WHERE fp = ? ORDER BY ts`, fp)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []LookupMatch{}
	for rows.Next() {
		var m LookupMatch
		if err := rows.Scan(&m.Time, &m.RequestID, &m.Team, &m.Type); err != nil {
			return nil, err
		}
		out = append(out, m)
	}
	return out, rows.Err()
}

// PruneBefore erases usage rows and fingerprints older than t (retention).
func (l *Ledger) PruneBefore(t time.Time) (int64, error) {
	l.Flush()
	cut := t.UTC().Format(time.RFC3339Nano)
	r1, err := l.db.Exec(`DELETE FROM usage WHERE ts < ?`, cut)
	if err != nil {
		return 0, err
	}
	r2, err := l.db.Exec(`DELETE FROM fingerprints WHERE ts < ?`, cut)
	if err != nil {
		return 0, err
	}
	a, _ := r1.RowsAffected()
	b, _ := r2.RowsAffected()
	return a + b, nil
}

// Oldest returns the time of the oldest usage row ("" if none).
func (l *Ledger) Oldest() string {
	var ts sql.NullString
	l.db.QueryRow(`SELECT MIN(ts) FROM usage`).Scan(&ts)
	return ts.String
}

// PIIByTeamDay returns personal-data detections per team per day for the
// last n days: team -> day -> count.
func (l *Ledger) PIIByTeamDay(days int) (map[string]map[string]int, error) {
	l.Flush()
	since := time.Now().UTC().AddDate(0, 0, -days+1).Format("2006-01-02")
	rows, err := l.db.Query(`SELECT team, day, COALESCE(SUM(pii),0) FROM usage WHERE day >= ? GROUP BY team, day`, since)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := map[string]map[string]int{}
	for rows.Next() {
		var team, day string
		var n int
		if err := rows.Scan(&team, &day, &n); err != nil {
			return nil, err
		}
		if out[team] == nil {
			out[team] = map[string]int{}
		}
		out[team][day] = n
	}
	return out, rows.Err()
}
