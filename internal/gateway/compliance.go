package gateway

import (
	"bufio"
	"bytes"
	"context"
	"crypto/hmac"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"io"
	"log"
	"net/http"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/srujaneenapati/pahara/internal/audit"
	"github.com/srujaneenapati/pahara/internal/pii"
	"github.com/srujaneenapati/pahara/internal/usage"
)

//go:embed compliance.html
var complianceHTML []byte

// Types not fingerprinted: they identify nobody on their own and would link
// unrelated people (everyone aged 34).
var noFingerprint = map[pii.Type]bool{pii.Age: true, pii.Date: true, pii.Unavailable: true}

type compliance struct {
	lookupKey []byte
	mu        sync.Mutex
	alerted   map[string]bool // team|day already alerted
	anomalies []Anomaly
	lastPrune string
}

// Anomaly: a team's personal-data volume today is far above its usual level.
type Anomaly struct {
	Team     string  `json:"team"`
	Day      string  `json:"day"`
	Today    int     `json:"today"`
	DailyAvg float64 `json:"daily_avg_7d"`
	Factor   float64 `json:"factor"`
}

func (s *Server) initCompliance() {
	s.comp = &compliance{alerted: map[string]bool{}}
	if env := s.cfg.Compliance.LookupKeyEnv; env != "" {
		if k := os.Getenv(env); len(k) >= 16 {
			s.comp.lookupKey = []byte(k)
		} else if k != "" {
			log.Printf("WARNING %s is shorter than 16 characters: identifier lookup is off", env)
		}
	}
	for _, w := range s.cfg.Compliance.Warnings {
		log.Printf("WARNING %s", w)
	}
}

func (c *compliance) fingerprint(t pii.Type, v string) string {
	m := hmac.New(sha256.New, c.lookupKey)
	m.Write([]byte(string(t) + ":" + pii.Normalize(t, v)))
	return hex.EncodeToString(m.Sum(nil))
}

// recordFingerprints stores keyed hashes of the identifiers in a request.
func (s *Server) recordFingerprints(requestID, team string, v *pii.Vault) {
	if s.comp == nil || s.comp.lookupKey == nil || s.ledger == nil || v == nil {
		return
	}
	var fps []usage.Fingerprint
	for _, tv := range v.Values() {
		t := pii.Type(tv[0])
		if noFingerprint[t] {
			continue
		}
		fps = append(fps, usage.Fingerprint{Type: tv[0], FP: s.comp.fingerprint(t, tv[1])})
	}
	if err := s.ledger.RecordFingerprints(requestID, team, fps); err != nil {
		log.Printf("fingerprint write failed: %v", err)
	}
}

// adminLookup answers a data-principal request: which requests involved
// this identifier? Only request ids, times and teams come back, and the
// lookup itself is written to the audit log (type only, never the value).
func (s *Server) adminLookup(w http.ResponseWriter, r *http.Request) {
	if !s.isAdmin(r) {
		apiError(w, http.StatusUnauthorized, "unauthorized", "admin key required")
		return
	}
	if s.comp == nil || s.comp.lookupKey == nil {
		apiError(w, http.StatusNotImplemented, "lookup_disabled",
			"identifier lookup is off: set compliance.lookup_key_env and that environment variable (16+ characters)")
		return
	}
	var in struct {
		Type  string `json:"type"`
		Value string `json:"value"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 4096)).Decode(&in); err != nil || in.Type == "" || in.Value == "" {
		apiError(w, http.StatusBadRequest, "invalid_request_error", `body must be {"type": "PAN", "value": "..."}`)
		return
	}
	t := pii.Type(strings.ToUpper(in.Type))
	matches, err := s.ledger.Lookup(s.comp.fingerprint(t, in.Value))
	if err != nil {
		apiError(w, http.StatusInternalServerError, "server_error", err.Error())
		return
	}
	if s.audit != nil {
		s.audit.Append(audit.Record{RequestID: newID(), Event: "lookup", Outcome: "ok",
			Detail: map[string]any{"type": string(t), "matches": len(matches)}})
	}
	writeJSON(w, http.StatusOK, map[string]any{"type": t, "count": len(matches), "matches": matches,
		"note": "only requests within the retention period are kept"})
}

// StartBackground runs retention once a day and the anomaly check every
// five minutes until ctx ends.
func (s *Server) StartBackground(ctx context.Context) {
	go func() {
		s.RunRetention(time.Now())
		s.CheckAnomalies(time.Now())
		ret := time.NewTicker(24 * time.Hour)
		an := time.NewTicker(5 * time.Minute)
		defer ret.Stop()
		defer an.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case now := <-ret.C:
				s.RunRetention(now)
			case now := <-an.C:
				s.CheckAnomalies(now)
			}
		}
	}()
}

// RunRetention erases ledger rows, fingerprints and audit records older than
// the retention period.
func (s *Server) RunRetention(now time.Time) {
	days := s.cfg.Compliance.RetentionDays
	if days <= 0 {
		return
	}
	cut := now.AddDate(0, 0, -days)
	var n1, n2 int64
	var err error
	if s.ledger != nil {
		if n1, err = s.ledger.PruneBefore(cut); err != nil {
			log.Printf("retention (usage): %v", err)
		}
	}
	if s.audit != nil {
		if n2, err = s.audit.Prune(cut); err != nil {
			log.Printf("retention (audit): %v", err)
		}
	}
	s.comp.mu.Lock()
	s.comp.lastPrune = now.UTC().Format(time.RFC3339)
	s.comp.mu.Unlock()
	if n1+n2 > 0 {
		log.Printf("retention: erased %d usage rows/fingerprints and %d audit records older than %s", n1, n2, cut.Format("2006-01-02"))
	}
}

// CheckAnomalies flags teams whose personal-data detections today are far
// above their 7-day daily average (a leak in progress, a misconfigured app,
// or someone pasting a customer list), and posts each new one to the webhook.
func (s *Server) CheckAnomalies(now time.Time) []Anomaly {
	if s.ledger == nil {
		return nil
	}
	data, err := s.ledger.PIIByTeamDay(8)
	if err != nil {
		log.Printf("anomaly check: %v", err)
		return nil
	}
	cc := s.cfg.Compliance
	today := now.UTC().Format("2006-01-02")
	var found []Anomaly
	for team, days := range data {
		sum := 0
		for i := 1; i <= 7; i++ {
			sum += days[now.UTC().AddDate(0, 0, -i).Format("2006-01-02")]
		}
		avg := float64(sum) / 7
		n := days[today]
		if float64(n) >= cc.AnomalyFactor*avg && float64(n)-avg >= float64(cc.AnomalyMin) {
			f := 0.0
			if avg > 0 {
				f = float64(n) / avg
			}
			found = append(found, Anomaly{Team: team, Day: today, Today: n, DailyAvg: avg, Factor: f})
		}
	}
	sort.Slice(found, func(i, j int) bool { return found[i].Team < found[j].Team })
	s.comp.mu.Lock()
	var fresh []Anomaly
	for _, a := range found {
		if !s.comp.alerted[a.Team+"|"+a.Day] {
			s.comp.alerted[a.Team+"|"+a.Day] = true
			fresh = append(fresh, a)
		}
	}
	s.comp.anomalies = found
	s.comp.mu.Unlock()
	for _, a := range fresh {
		log.Printf("ALERT team %s sent %d personal-data values today vs a daily average of %.1f", a.Team, a.Today, a.DailyAvg)
		if cc.AlertWebhook != "" {
			b, _ := json.Marshal(map[string]any{"alert": "personal_data_spike", "anomaly": a})
			go func() {
				c := &http.Client{Timeout: 5 * time.Second}
				if resp, err := c.Post(cc.AlertWebhook, "application/json", bytes.NewReader(b)); err == nil {
					resp.Body.Close()
				} else {
					log.Printf("alert webhook: %v", err)
				}
			}()
		}
	}
	return found
}

func (s *Server) currentAnomalies() []Anomaly {
	s.comp.mu.Lock()
	defer s.comp.mu.Unlock()
	return append([]Anomaly(nil), s.comp.anomalies...)
}

// adminCompliance builds the compliance report for the last N days from the
// audit log: what personal data was processed, by whom, where it went, what
// was blocked or withheld, which controls are configured, and whether the
// log is intact.
func (s *Server) adminCompliance(w http.ResponseWriter, r *http.Request) {
	if !s.isAdmin(r) {
		apiError(w, http.StatusUnauthorized, "unauthorized", "admin key required")
		return
	}
	days, _ := strconv.Atoi(r.URL.Query().Get("days"))
	if days <= 0 {
		days = 30
	}
	writeJSON(w, http.StatusOK, s.complianceReport(days, time.Now()))
}

func (s *Server) adminComplianceReport(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'")
	w.Write(complianceHTML)
}

type teamRow struct {
	Team         string         `json:"team"`
	Requests     int            `json:"requests"`
	WithPersonal int            `json:"requests_with_personal_data"`
	Detections   map[string]int `json:"detections"`
	Blocked      int            `json:"blocked"`
	Models       map[string]int `json:"models"`
}

func (s *Server) complianceReport(days int, now time.Time) map[string]any {
	since := now.AddDate(0, 0, -days)
	if s.audit != nil {
		s.audit.Flush()
	}
	teams := map[string]*teamRow{}
	detections := map[string]int{}
	outcomes := map[string]int{}
	flows := map[string]int{}
	var total, withPII, lookups int
	var first, last string
	var prunes []map[string]any
	if f, err := os.Open(s.auditPath); err == nil {
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 1<<20), 1<<24)
		for sc.Scan() {
			var rec audit.Record
			if json.Unmarshal(sc.Bytes(), &rec) != nil {
				continue
			}
			switch rec.Event {
			case "checkpoint":
				continue
			case "retention_prune":
				prunes = append(prunes, map[string]any{"time": rec.Time, "detail": rec.Detail})
				continue
			case "lookup":
				lookups++
				continue
			}
			t, err := time.Parse(time.RFC3339Nano, rec.Time)
			if err != nil || t.Before(since) {
				continue
			}
			if first == "" {
				first = rec.Time
			}
			last = rec.Time
			total++
			tr := teams[rec.Team]
			if tr == nil {
				tr = &teamRow{Team: rec.Team, Detections: map[string]int{}, Models: map[string]int{}}
				teams[rec.Team] = tr
			}
			tr.Requests++
			if len(rec.PII) > 0 {
				withPII++
				tr.WithPersonal++
			}
			for k, n := range rec.PII {
				detections[k] += n
				tr.Detections[k] += n
			}
			outcomes[rec.Outcome]++
			if strings.HasPrefix(rec.Outcome, "blocked") {
				tr.Blocked++
			}
			m := rec.RoutedModel
			if m == "" {
				m = rec.Model
			}
			if rec.Provider != "" && m != "" {
				tr.Models[rec.Provider+" / "+m]++
			}
			for _, fl := range rec.Flows {
				flows[fl.Action+" "+strings.Join(fl.Types, "+")+" in "+fl.Tool]++
			}
		}
		f.Close()
	}
	var teamList []*teamRow
	for _, t := range teams {
		teamList = append(teamList, t)
	}
	sort.Slice(teamList, func(i, j int) bool { return teamList[i].Team < teamList[j].Team })

	n, verr := audit.VerifyFile(s.auditPath)
	integrity := map[string]any{"intact": verr == nil, "records": n}
	if verr != nil {
		integrity["error"] = verr.Error()
	}

	// where data can go: providers and their endpoints (data leaves only in redacted form)
	var destinations []map[string]any
	for name, p := range s.cfg.Providers {
		destinations = append(destinations, map[string]any{"provider": name, "type": p.Type, "base_url": p.BaseURL})
	}
	sort.Slice(destinations, func(i, j int) bool {
		return destinations[i]["provider"].(string) < destinations[j]["provider"].(string)
	})

	controls := map[string]any{}
	for name, p := range s.cfg.Policies {
		pp := p.PII()
		blockT, allowT := []string{}, []string{}
		for t, a := range pp.Types {
			switch a {
			case pii.ActionBlock:
				blockT = append(blockT, string(t))
			case pii.ActionAllow:
				allowT = append(allowT, string(t))
			}
		}
		sort.Strings(blockT)
		sort.Strings(allowT)
		var rules []string
		for _, tr := range p.ToolRules {
			rules = append(rules, strings.Join(tr.Tools, ",")+": "+tr.Action+" "+strings.Join(tr.Deny, ","))
		}
		mode := "off"
		if p.ML {
			mode = "on"
			if p.MLMode != "" {
				mode = p.MLMode
			}
		}
		controls[name] = map[string]any{"default_action": string(pp.Default), "blocked_types": blockT,
			"allowed_types": allowT, "name_address_model": mode, "prompt_injection": p.Injection,
			"tool_rules": rules, "cache": s.cfg.Cache.Enabled && !p.NoCache}
	}
	keysByPolicy := map[string][]string{}
	for _, k := range s.cfg.Keys {
		keysByPolicy[k.Policy] = append(keysByPolicy[k.Policy], k.Team)
	}

	s.comp.mu.Lock()
	lastPrune := s.comp.lastPrune
	s.comp.mu.Unlock()
	retention := map[string]any{"retention_days": s.cfg.Compliance.RetentionDays, "last_run": lastPrune,
		"erasures": prunes, "meets_dpdp_one_year_minimum": s.cfg.Compliance.RetentionDays <= 0 || s.cfg.Compliance.RetentionDays >= 365}
	if s.ledger != nil {
		retention["oldest_usage_record"] = s.ledger.Oldest()
	}

	out := map[string]any{
		"generated_at": now.UTC().Format(time.RFC3339), "period_days": days,
		"period": map[string]any{"from": since.UTC().Format(time.RFC3339), "first_record": first, "last_record": last},
		"summary": map[string]any{"requests": total, "requests_with_personal_data": withPII,
			"detections_by_type": detections, "outcomes": outcomes, "tool_call_flow_decisions": flows,
			"data_principal_lookups": lookups},
		"teams": teamList, "audit_integrity": integrity, "destinations": destinations,
		"controls": controls, "policies_by_team": keysByPolicy, "retention": retention,
		"anomalies":   s.currentAnomalies(),
		"lookup":      map[string]any{"enabled": s.comp.lookupKey != nil},
		"stored_data": "The audit log and usage ledger store types, counts, teams and decisions. They never store prompt text or personal-data values. Fingerprints are keyed hashes (HMAC-SHA256).",
	}
	if s.mlHealth != nil {
		st := s.mlHealth.Status()
		st["note"] = "fail_open_requests went out without name and address redaction while the detector was down"
		out["name_address_detector"] = st
	}
	return out
}
