package gateway

import (
	_ "embed"
	"net/http"
	"strconv"
)

//go:embed dashboard.html
var dashboardHTML []byte

// adminStats returns spend, savings, cache and outcome numbers for the last
// N days (?days=30) plus live cache counters.
func (s *Server) adminStats(w http.ResponseWriter, r *http.Request) {
	if !s.isAdmin(r) {
		apiError(w, http.StatusUnauthorized, "unauthorized", "admin key required")
		return
	}
	days, _ := strconv.Atoi(r.URL.Query().Get("days"))
	st, err := s.ledger.Stats(days)
	if err != nil {
		apiError(w, http.StatusInternalServerError, "server_error", err.Error())
		return
	}
	live := map[string]any{"enabled": s.exact != nil}
	if s.exact != nil {
		h, m := s.exact.Stats()
		live["exact"] = map[string]any{"entries": s.exact.Len(), "hits": h, "misses": m}
	}
	if s.semantic != nil {
		h, m := s.semantic.Stats()
		live["semantic"] = map[string]any{"entries": s.semantic.Len(), "hits": h, "misses": m,
			"threshold": s.semantic.Threshold}
	}
	var budgets []any
	for _, k := range s.cfg.Keys {
		budgets = append(budgets, map[string]any{"key_id": k.ID, "team": k.Team, "spent_usd": s.ledger.Spent(k.ID),
			"budget_usd": k.MonthlyBudgetUSD})
	}
	out := map[string]any{"stats": st, "cache": live, "budgets": budgets}
	if s.mlHealth != nil {
		out["ml_detector"] = s.mlHealth.Status()
	}
	out["anomalies"] = s.currentAnomalies()
	writeJSON(w, http.StatusOK, out)
}

// adminDashboard serves a static page. It holds no data: the page asks for
// the admin key and calls /admin/stats with it, so the key never goes in a URL.
func (s *Server) adminDashboard(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'")
	w.Write(dashboardHTML)
}
