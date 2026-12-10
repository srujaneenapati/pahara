// Package gateway is the HTTP front end: an OpenAI-compatible API that
// authenticates teams, enforces budgets, strips hidden characters, scans for
// prompt injection, redacts personal data, calls the upstream model,
// restores the data in the reply (including streamed replies), and writes a
// usage record and a tamper-evident audit record for every request.
package gateway

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/srujaneenapati/pahara/internal/audit"
	"github.com/srujaneenapati/pahara/internal/cache"
	"github.com/srujaneenapati/pahara/internal/config"
	"github.com/srujaneenapati/pahara/internal/flow"
	"github.com/srujaneenapati/pahara/internal/guard"
	"github.com/srujaneenapati/pahara/internal/pii"
	"github.com/srujaneenapati/pahara/internal/provider"
	"github.com/srujaneenapati/pahara/internal/router"
	"github.com/srujaneenapati/pahara/internal/usage"
)

const maxBody = 10 << 20

type Server struct {
	cfg       *config.Config
	providers map[string]provider.Provider
	keys      map[string]config.KeyConfig // sha256(key) -> key
	redactors map[string]*pii.Redactor    // policy name -> redactor
	scanner   guard.Scanner
	ledger    *usage.Ledger
	audit     *audit.Log
	auditPath string
	m         *metrics
	exact     *cache.LRU      // nil when caching is off
	semantic  *cache.Semantic // nil when semantic caching is off
	embedder  Embedder
	limiter   *router.Limiter
	learned   map[string]LearnedRouter // route name -> learned router
	mlHealth  *pii.MLHealth            // nil without an ML detector
	flows     map[string]flow.Policy   // policy name -> tool-call data-flow rules
	comp      *compliance
}

type Options struct {
	Detectors []pii.Detector // extra detectors for every policy
	ML        pii.Detector   // overrides the ML detector built from config (tests)
	Scanner   guard.Scanner
	Embedder  Embedder      // overrides the embedder built from config (tests)
	Router    LearnedRouter // overrides learned routers built from config (tests)
}

func New(cfg *config.Config, ledger *usage.Ledger, auditLog *audit.Log, auditPath string, opt Options) (*Server, error) {
	s := &Server{cfg: cfg, providers: map[string]provider.Provider{}, keys: map[string]config.KeyConfig{},
		redactors: map[string]*pii.Redactor{}, scanner: opt.Scanner, ledger: ledger, audit: auditLog,
		auditPath: auditPath, m: newMetrics()}
	if s.scanner == nil {
		s.scanner = guard.Heuristic{}
	}
	s.limiter = router.NewLimiter()
	s.initCompliance()
	s.flows = map[string]flow.Policy{}
	for name, p := range cfg.Policies {
		fp, err := p.Flow()
		if err != nil {
			return nil, fmt.Errorf("policy %q: %w", name, err)
		}
		s.flows[name] = fp
	}
	s.learned = map[string]LearnedRouter{}
	for _, rt := range cfg.Routes {
		if !rt.Learned {
			continue
		}
		if opt.Router != nil {
			s.learned[rt.Name] = opt.Router
		} else {
			s.learned[rt.Name] = NewHTTPRouter(rt.RouterURL, time.Duration(rt.TimeoutMS)*time.Millisecond)
		}
	}
	if cc := cfg.Cache; cc.Enabled {
		ttl := time.Duration(cc.TTLSeconds) * time.Second
		if cc.TTLSeconds == 0 {
			ttl = 24 * time.Hour
		}
		s.exact = cache.NewLRU(cc.MaxEntries, ttl)
		if cc.Semantic.Enabled {
			s.semantic = cache.NewSemantic(cc.Semantic.MaxEntries, ttl, cc.Semantic.Threshold)
			s.embedder = opt.Embedder
			if s.embedder == nil {
				s.embedder = NewHTTPEmbedder(cc.Semantic.EmbedURL, time.Duration(cc.Semantic.TimeoutMS)*time.Millisecond)
			}
		}
	}
	for name, pc := range cfg.Providers {
		p, err := provider.New(pc)
		if err != nil {
			return nil, err
		}
		s.providers[name] = p
	}
	for _, k := range cfg.Keys {
		s.keys[k.Hash()] = k
	}
	base := append([]pii.Detector{pii.NewRuleDetector()}, opt.Detectors...)
	var httpML *pii.HTTPDetector
	if cfg.MLDetector.URL != "" {
		httpML = pii.NewHTTPDetector(cfg.MLDetector.URL, time.Duration(cfg.MLDetector.TimeoutMS)*time.Millisecond,
			cfg.MLDetector.MinScore, cfg.MLDetector.FailOpen)
	}
	for name, p := range cfg.Policies {
		pol := p.PII()
		dets := base
		var ml pii.Detector
		switch {
		case opt.ML != nil:
			ml = opt.ML
		case httpML != nil:
			ml = httpML.WithMode(p.MLMode)
		}
		if p.ML && ml != nil {
			dets = append(append([]pii.Detector{}, base...), ml)
			if !cfg.MLDetector.FailOpen {
				pol.Types[pii.Unavailable] = pii.ActionBlock // fail closed
			}
		}
		s.redactors[name] = pii.NewRedactor(pol, dets...)
	}
	if httpML != nil {
		s.mlHealth = httpML.Health
		currentML.Store(httpML.Health)
	}
	return s, nil
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", s.chat)
	mux.HandleFunc("GET /v1/models", s.models)
	mux.HandleFunc("POST /v1/pahara/scan", s.scan)
	mux.HandleFunc("GET /admin/usage", s.adminUsage)
	mux.HandleFunc("GET /admin/audit/verify", s.adminVerify)
	mux.HandleFunc("GET /admin/stats", s.adminStats)
	mux.HandleFunc("GET /admin/dashboard", s.adminDashboard)
	mux.HandleFunc("POST /admin/lookup", s.adminLookup)
	mux.HandleFunc("GET /admin/compliance", s.adminCompliance)
	mux.HandleFunc("GET /admin/compliance/report", s.adminComplianceReport)
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) { w.Write([]byte("ok\n")) })
	return mux
}

// ---------------- helpers ----------------

func newID() string {
	b := make([]byte, 12)
	rand.Read(b)
	return "req_" + hex.EncodeToString(b)
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}

// apiError writes an OpenAI-style error so existing SDKs surface it nicely.
func apiError(w http.ResponseWriter, status int, typ, msg string) {
	writeJSON(w, status, map[string]any{"error": map[string]any{"message": msg, "type": typ, "code": typ}})
}

func (s *Server) authenticate(r *http.Request) (config.KeyConfig, bool) {
	tok := strings.TrimSpace(strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer "))
	if tok == "" {
		tok = r.Header.Get("x-api-key")
	}
	if tok == "" {
		return config.KeyConfig{}, false
	}
	k, ok := s.keys[config.HashKey(tok)]
	return k, ok
}

func (s *Server) isAdmin(r *http.Request) bool {
	tok := strings.TrimSpace(strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer "))
	return s.cfg.AdminKey != "" && tok == s.cfg.AdminKey
}

// ---------------- request processing ----------------

type inspection struct {
	vault      *pii.Vault
	injection  guard.Result
	injSignals []string
}

// processMessages strips hidden characters, scans for injection and redacts
// every text field of every message in place.
func (s *Server) processMessages(raw json.RawMessage, red *pii.Redactor, style pii.Style) ([]map[string]any, *inspection, error) {
	var msgs []map[string]any
	if err := json.Unmarshal(raw, &msgs); err != nil {
		return nil, nil, fmt.Errorf("messages must be an array of objects: %w", err)
	}
	ins := &inspection{vault: pii.NewVaultStyle(style)}
	sigs := map[string]bool{}
	// handle scans the raw text for injection (hidden characters are
	// themselves a signal), strips hidden characters, then redacts.
	handle := func(text string, role string) (string, error) {
		if role == "user" || role == "tool" || role == "function" {
			res := s.scanner.Scan(text, role != "user")
			if res.Score > ins.injection.Score {
				ins.injection.Score = res.Score
			}
			for _, sg := range res.Signals {
				sigs[sg.Name] = true
			}
		}
		return red.Redact(guard.StripHidden(text), ins.vault)
	}
	for _, m := range msgs {
		role, _ := m["role"].(string)
		switch c := m["content"].(type) {
		case string:
			out, err := handle(c, role)
			if err != nil {
				return nil, ins, err
			}
			m["content"] = out
		case []any:
			for _, part := range c {
				pm, ok := part.(map[string]any)
				if !ok {
					continue
				}
				if t, _ := pm["type"].(string); t == "text" {
					text, _ := pm["text"].(string)
					out, err := handle(text, role)
					if err != nil {
						return nil, ins, err
					}
					pm["text"] = out
				}
			}
		}
		// Arguments of earlier tool calls in the history can carry data too.
		if calls, ok := m["tool_calls"].([]any); ok {
			for _, c := range calls {
				cm, _ := c.(map[string]any)
				fn, _ := cm["function"].(map[string]any)
				if args, ok := fn["arguments"].(string); ok {
					out, err := red.Redact(args, ins.vault)
					if err != nil {
						return nil, ins, err
					}
					fn["arguments"] = out
				}
			}
		}
	}
	for k := range sigs {
		ins.injSignals = append(ins.injSignals, k)
	}
	sort.Strings(ins.injSignals)
	return msgs, ins, nil
}

// restoreAll replaces placeholders in every string in a JSON tree.
func restoreAll(v any, vault *pii.Vault) any {
	switch x := v.(type) {
	case string:
		return vault.Restore(x)
	case map[string]any:
		for k, val := range x {
			x[k] = restoreAll(val, vault)
		}
	case []any:
		for i, val := range x {
			x[i] = restoreAll(val, vault)
		}
	}
	return v
}

// restoreReply restores a chat.completion body for the client. Tool-call
// arguments go through the data-flow policy instead of plain restore, so
// denied kinds of personal data stay as placeholders (or the reply is blocked).
func restoreReply(body map[string]any, v *pii.Vault, fp flow.Policy) (decs []flow.Decision, blocked bool) {
	type held struct {
		fn   map[string]any
		args string
	}
	var hold []held
	choices, _ := body["choices"].([]any)
	for _, c := range choices {
		cm, _ := c.(map[string]any)
		msg, _ := cm["message"].(map[string]any)
		calls, _ := msg["tool_calls"].([]any)
		for _, call := range calls {
			callm, _ := call.(map[string]any)
			fn, _ := callm["function"].(map[string]any)
			if a, ok := fn["arguments"].(string); ok {
				hold = append(hold, held{fn, a})
				fn["arguments"] = ""
			}
		}
	}
	restoreAll(body, v)
	for _, h := range hold {
		name, _ := h.fn["name"].(string)
		args, d, b := fp.Apply(name, h.args, v)
		h.fn["arguments"] = args
		decs = append(decs, d...)
		blocked = blocked || b
	}
	return decs, blocked
}

// recordFlows puts flow decisions into the audit record and a response header.
func recordFlows(w http.ResponseWriter, rec *audit.Record, decs []flow.Decision) {
	var parts []string
	for _, d := range decs {
		ev := audit.FlowEvent{Tool: d.Tool, Action: string(d.Action), Reason: d.Reason}
		for _, t := range d.Types {
			ev.Types = append(ev.Types, string(t))
		}
		rec.Flows = append(rec.Flows, ev)
		parts = append(parts, fmt.Sprintf("%s %s in %s", d.Action, strings.Join(ev.Types, "+"), d.Tool))
	}
	if len(parts) > 0 && w != nil {
		w.Header().Set("X-Pahara-Flow", strings.Join(parts, "; "))
	}
}

func flowBlockedMessage(decs []flow.Decision) string {
	var parts []string
	for _, d := range decs {
		if d.Action == flow.Block {
			var ts []string
			for _, t := range d.Types {
				ts = append(ts, string(t))
			}
			parts = append(parts, fmt.Sprintf("%s may not receive %s (%s)", d.Tool, strings.Join(ts, ", "), d.Reason))
		}
	}
	return "reply blocked by data-flow policy: " + strings.Join(parts, "; ")
}

func piiCounts(v *pii.Vault) map[string]int {
	if len(v.Found) == 0 {
		return nil
	}
	out := map[string]int{}
	for t, n := range v.Found {
		out[string(t)] = n
	}
	return out
}

// ---------------- /v1/chat/completions ----------------

func (s *Server) chat(w http.ResponseWriter, r *http.Request) {
	start := time.Now()
	rec := audit.Record{RequestID: newID()}
	w.Header().Set("X-Pahara-Request-Id", rec.RequestID)
	var upstreamTime time.Duration
	defer func() {
		rec.LatencyMS = time.Since(start).Milliseconds()
		// Every authenticated request is recorded (also blocked, failed and
		// cached ones), so the dashboard can show what was saved and stopped.
		if s.ledger != nil && rec.KeyID != "" {
			n := 0
			for _, c := range rec.PII {
				n += c
			}
			if err := s.ledger.Record(usage.Entry{RequestID: rec.RequestID, KeyID: rec.KeyID, Team: rec.Team,
				Model: rec.Model, PromptTokens: rec.PromptTokens, CompletionTokens: rec.CompletionTokens,
				CostUSD: rec.CostUSD, Cache: rec.Cache, SavedUSD: rec.SavedUSD, RoutedModel: rec.RoutedModel,
				Outcome: rec.Outcome, PII: n, LatencyMS: rec.LatencyMS}); err != nil {
				log.Printf("usage write failed: %v", err)
			}
		}
		if s.audit != nil {
			if _, err := s.audit.Append(rec); err != nil {
				log.Printf("audit write failed: %v", err)
			}
		}
		s.m.observe(rec, time.Since(start), upstreamTime)
	}()
	fail := func(status int, outcome, typ, msg string) {
		rec.Status, rec.Outcome, rec.Error = status, outcome, msg
		apiError(w, status, typ, msg)
	}

	key, ok := s.authenticate(r)
	if !ok {
		fail(http.StatusUnauthorized, "unauthorized", "invalid_api_key", "missing or invalid API key")
		return
	}
	rec.KeyID, rec.Team = key.ID, key.Team

	var body map[string]json.RawMessage
	if err := json.NewDecoder(io.LimitReader(r.Body, maxBody)).Decode(&body); err != nil {
		fail(http.StatusBadRequest, "bad_request", "invalid_request_error", "invalid JSON body")
		return
	}
	var modelName string
	json.Unmarshal(body["model"], &modelName)
	rec.Model = modelName
	route, isRoute := s.cfg.Route(modelName)
	if !isRoute {
		m, ok := s.cfg.Model(modelName)
		if !ok {
			fail(http.StatusNotFound, "bad_request", "model_not_found", fmt.Sprintf("model %q is not configured", modelName))
			return
		}
		rec.Provider = m.Provider
	}
	if !key.Allows(modelName) {
		fail(http.StatusForbidden, "forbidden", "model_not_allowed", fmt.Sprintf("this key may not use model %q", modelName))
		return
	}
	if key.MonthlyBudgetUSD > 0 && s.ledger != nil && s.ledger.Spent(key.ID) >= key.MonthlyBudgetUSD {
		fail(http.StatusTooManyRequests, "budget_exceeded", "budget_exceeded",
			fmt.Sprintf("team %s has used its monthly budget of $%.2f", key.Team, key.MonthlyBudgetUSD))
		return
	}
	estTokens := len(body["messages"])/4 + 1
	if ok, wait := s.limiter.Allow(key.ID, key.RequestsPerMin, key.TokensPerMin, estTokens); !ok {
		w.Header().Set("Retry-After", fmt.Sprint(int(math.Ceil(wait.Seconds()))))
		fail(http.StatusTooManyRequests, "rate_limited", "rate_limit_exceeded",
			fmt.Sprintf("rate limit for key %s reached; retry in %.0fs", key.ID, math.Ceil(wait.Seconds())))
		return
	}
	var stream bool
	json.Unmarshal(body["stream"], &stream)
	rec.Stream = stream
	var so struct {
		IncludeUsage bool `json:"include_usage"`
	}
	json.Unmarshal(body["stream_options"], &so)

	policy := s.cfg.Policies[key.Policy]
	msgs, ins, err := s.processMessages(body["messages"], s.redactors[key.Policy], pii.Style(policy.PlaceholderStyle))
	if ins != nil {
		rec.PII = piiCounts(ins.vault)
		if s.comp.lookupKey != nil && len(rec.PII) > 0 {
			go s.recordFingerprints(rec.RequestID, key.Team, ins.vault)
		}
	}
	var blocked *pii.BlockedError
	if errors.As(err, &blocked) {
		// count what we saw even though the request was rejected
		fail(http.StatusBadRequest, "blocked_pii", "data_policy_violation", blocked.Error())
		return
	}
	if err != nil {
		fail(http.StatusBadRequest, "bad_request", "invalid_request_error", err.Error())
		return
	}
	rec.InjectionScore, rec.InjectionSignals = ins.injection.Score, ins.injSignals
	rec.Redacted = ins.vault.Len()
	threshold := policy.InjectionThreshold
	if threshold == 0 {
		threshold = 0.7
	}
	if ins.injection.Score > 0 {
		w.Header().Set("X-Pahara-Injection-Score", fmt.Sprintf("%.3f", ins.injection.Score))
	}
	if policy.Injection == "block" && ins.injection.Score >= threshold {
		fail(http.StatusBadRequest, "blocked_injection", "prompt_injection_detected",
			fmt.Sprintf("request blocked: likely prompt injection (score %.2f; signals: %s)",
				ins.injection.Score, strings.Join(ins.injSignals, ", ")))
		return
	}

	// Routing works on the redacted conversation (the score never needs
	// personal data) and yields an ordered chain of models to try.
	var chain []config.ModelConfig
	userText, lastUser, lastIsUser := conversationText(msgs)
	if isRoute {
		var d router.Decision
		source := "heuristic"
		if lr := s.learned[route.Name]; lr != nil {
			if p, err := lr.Predict(r.Context(), userText); err == nil {
				th := route.Threshold
				if th == 0 {
					th = 0.5
				}
				d = router.Decision{Score: p, Strong: p >= th, Reasons: []string{"learned"}}
				source = "learned"
				switch strings.ToLower(r.Header.Get("X-Pahara-Route")) {
				case "strong":
					d.Strong = true
				case "cheap":
					d.Strong = false
				}
			} else {
				log.Printf("learned router unavailable, using heuristic: %v", err)
				source = "heuristic-fallback"
			}
		}
		if source != "learned" {
			th := route.Threshold
			if route.Learned {
				th = 0 // a probability threshold means nothing to the heuristic: use its default
			}
			d = router.Decide(userText, lastUser, len(msgs), th, r.Header.Get("X-Pahara-Route"))
		}
		w.Header().Set("X-Pahara-Route-Source", source)
		first, second := route.Cheap, route.Strong
		if d.Strong {
			first, second = second, first
		}
		chain = dedupeModels(append(s.cfg.Chain(first), s.cfg.Chain(second)...))
		w.Header().Set("X-Pahara-Route-Score", fmt.Sprintf("%.2f", d.Score))
	} else {
		chain = s.cfg.Chain(modelName)
	}

	// Cache lookup, on the redacted request: the key and the entry contain
	// placeholders, never values, and a hit is restored with THIS request's
	// own values.
	cacheable := s.exact != nil && !policy.NoCache && (s.cfg.Cache.Nondeterministic || deterministic(body))
	var ckey, cctx, cguard string
	var vec []float32
	if cacheable {
		scope := key.Team + "/" + key.Policy
		if s.cfg.Cache.Scope == "global" {
			scope = "global/" + key.Policy
		}
		ckey = cache.Key(scope, modelName, msgs, body)
		if e, ok := s.exact.Get(ckey); ok {
			s.serveCached(w, e, "exact", stream, so.IncludeUsage, ins.vault, modelName, &rec, s.flows[key.Policy])
			return
		}
		if s.semantic != nil && lastIsUser {
			cctx = cache.Key(scope, modelName, msgs[:len(msgs)-1], body)
			cguard = cache.Guard(lastUser)
			if v, err := s.embedder.Embed(r.Context(), lastUser); err == nil {
				vec = cache.Normalize(v)
				if e, sim, ok := s.semantic.Lookup(vec, scope, modelName, cctx, cguard); ok {
					w.Header().Set("X-Pahara-Cache-Similarity", fmt.Sprintf("%.3f", sim))
					s.serveCached(w, e, "semantic", stream, so.IncludeUsage, ins.vault, modelName, &rec, s.flows[key.Policy])
					return
				}
			} else {
				log.Printf("embedding failed, semantic cache skipped: %v", err)
			}
		}
		w.Header().Set("X-Pahara-Cache", "miss")
	}

	if rec.Redacted > 0 {
		if note := policy.Note(pii.SystemNote); note != "" && ins.vault.Style() == pii.StyleToken {
			msgs = append([]map[string]any{{"role": "system", "content": note}}, msgs...)
		}
		w.Header().Set("X-Pahara-Redacted", fmt.Sprint(rec.Redacted))
	}
	mb, _ := json.Marshal(msgs)
	body["messages"] = mb

	// Try the chain in order. A failed attempt falls through to the next
	// model only while nothing has been sent to the client.
	var u provider.Usage
	var used config.ModelConfig
	var stored []byte // redacted reply, for the cache
	t0 := time.Now()
	for i, m := range chain {
		used = m
		rec.Provider = m.Provider
		w.Header().Set("X-Pahara-Model", m.Name)
		req := &provider.Request{Body: body, Model: m.UpstreamModel(), Stream: stream, ClientWantsUsage: so.IncludeUsage}
		prov := s.providers[m.Provider]
		if stream {
			var capt *streamCapture
			if cacheable {
				capt = &streamCapture{}
			}
			u, err = s.streamChat(w, r.Context(), prov, req, ins.vault, modelName, &rec, capt, s.flows[key.Policy])
			if err == nil && capt != nil {
				stored = capt.body(modelName, u)
			}
		} else {
			var resp *provider.Response
			resp, err = prov.Chat(r.Context(), req)
			if err == nil {
				u = resp.Usage
				resp.Body["model"] = modelName
				if cacheable && cacheableReply(resp.Body) {
					stored, _ = json.Marshal(resp.Body) // before restore: placeholders only
				}
				decs, blocked := restoreReply(resp.Body, ins.vault, s.flows[key.Policy])
				recordFlows(w, &rec, decs)
				if blocked {
					fail(http.StatusForbidden, "blocked_flow", "data_flow_violation", flowBlockedMessage(decs))
				} else {
					rec.Status, rec.Outcome = http.StatusOK, "ok"
					writeJSON(w, http.StatusOK, resp.Body)
				}
			}
		}
		if err == nil || rec.Status != 0 || i == len(chain)-1 || !retryable(r.Context(), err) {
			break
		}
		log.Printf("request %s: %s failed (%v), falling back to %s", rec.RequestID, m.Name, err, chain[i+1].Name)
		rec.Fallbacks++
	}
	upstreamTime = time.Since(t0)
	rec.RoutedModel = used.Name
	if err != nil {
		var ue *provider.UpstreamError
		status := http.StatusBadGateway
		if errors.As(err, &ue) {
			status = ue.Status
		}
		if rec.Status == 0 { // nothing sent to the client yet
			fail(status, "upstream_error", "upstream_error", err.Error())
		} else {
			rec.Outcome, rec.Error = "upstream_error", err.Error()
		}
	}
	rec.PromptTokens, rec.CompletionTokens = u.PromptTokens, u.CompletionTokens
	rec.CostUSD = used.Cost(u.PromptTokens, u.CompletionTokens)
	s.limiter.Adjust(key.ID, key.TokensPerMin, estTokens, u.PromptTokens)
	if err == nil && stored != nil {
		e := &cache.Entry{Body: stored, PromptTokens: u.PromptTokens, CompletionTokens: u.CompletionTokens,
			CostUSD: rec.CostUSD, Model: used.Name, Created: time.Now()}
		s.exact.Put(ckey, e)
		if vec != nil {
			scope := key.Team + "/" + key.Policy
			if s.cfg.Cache.Scope == "global" {
				scope = "global/" + key.Policy
			}
			s.semantic.Add(vec, scope, modelName, cctx, cguard, e)
		}
	}
}

// serveCached answers from the cache: the stored (redacted) reply is
// restored with the current request's vault and sent as JSON or replayed
// as a stream.
func (s *Server) serveCached(w http.ResponseWriter, e *cache.Entry, kind string, stream, wantUsage bool,
	vault *pii.Vault, modelName string, rec *audit.Record, fp flow.Policy) {
	var b map[string]any
	if err := json.Unmarshal(e.Body, &b); err != nil {
		apiError(w, http.StatusInternalServerError, "server_error", "corrupt cache entry")
		return
	}
	b["id"] = "chatcmpl-" + strings.TrimPrefix(rec.RequestID, "req_")
	b["model"] = modelName
	b["created"] = time.Now().Unix()
	decs, blocked := restoreReply(b, vault, fp)
	recordFlows(w, rec, decs)
	if blocked {
		rec.Status, rec.Outcome, rec.Error = http.StatusForbidden, "blocked_flow", flowBlockedMessage(decs)
		apiError(w, http.StatusForbidden, "data_flow_violation", flowBlockedMessage(decs))
		return
	}
	rec.Status, rec.Outcome = http.StatusOK, "ok"
	rec.Cache, rec.SavedUSD, rec.RoutedModel = kind, e.CostUSD, e.Model
	w.Header().Set("X-Pahara-Cache", kind)
	w.Header().Set("X-Pahara-Model", e.Model)
	if !stream {
		writeJSON(w, http.StatusOK, b)
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	emit := func(v any) {
		j, _ := json.Marshal(v)
		fmt.Fprintf(w, "data: %s\n\n", j)
	}
	chunk := func(choices []any) map[string]any {
		return map[string]any{"id": b["id"], "object": "chat.completion.chunk", "created": b["created"],
			"model": modelName, "choices": choices}
	}
	choices, _ := b["choices"].([]any)
	for _, c := range choices {
		cm, _ := c.(map[string]any)
		msg, _ := cm["message"].(map[string]any)
		delta := map[string]any{"role": "assistant", "content": msg["content"]}
		if tc, ok := msg["tool_calls"]; ok {
			delta["tool_calls"] = tc
		}
		emit(chunk([]any{map[string]any{"index": cm["index"], "delta": delta, "finish_reason": nil}}))
		emit(chunk([]any{map[string]any{"index": cm["index"], "delta": map[string]any{}, "finish_reason": cm["finish_reason"]}}))
	}
	if wantUsage {
		c := chunk([]any{})
		c["usage"] = b["usage"]
		emit(c)
	}
	fmt.Fprint(w, "data: [DONE]\n\n")
	if f, ok := w.(http.Flusher); ok {
		f.Flush()
	}
}

// deterministic reports whether the client asked for repeatable answers
// (temperature 0). Without it, clients expect varied replies, so the cache
// stays out of the way unless cache_nondeterministic is set.
func deterministic(body map[string]json.RawMessage) bool {
	var t *float64
	if json.Unmarshal(body["temperature"], &t) != nil || t == nil {
		return false
	}
	var n int
	json.Unmarshal(body["n"], &n)
	return *t == 0 && n <= 1
}

// cacheableReply skips truncated or filtered answers.
func cacheableReply(b map[string]any) bool {
	choices, _ := b["choices"].([]any)
	if len(choices) == 0 {
		return false
	}
	for _, c := range choices {
		cm, _ := c.(map[string]any)
		if fr, _ := cm["finish_reason"].(string); fr != "stop" && fr != "tool_calls" {
			return false
		}
	}
	return true
}

// retryable: provider overloaded, down or rate limited, or the network
// failed; not client errors and not a cancelled request.
func retryable(ctx context.Context, err error) bool {
	if ctx.Err() != nil {
		return false
	}
	var ue *provider.UpstreamError
	if errors.As(err, &ue) {
		return ue.Status == http.StatusTooManyRequests || ue.Status >= 500
	}
	return true
}

func dedupeModels(ms []config.ModelConfig) []config.ModelConfig {
	seen := map[string]bool{}
	var out []config.ModelConfig
	for _, m := range ms {
		if !seen[m.Name] {
			seen[m.Name] = true
			out = append(out, m)
		}
	}
	return out
}

// conversationText returns all user/tool text, the last user message, and
// whether the conversation ends with a user message.
func conversationText(msgs []map[string]any) (all, last string, lastIsUser bool) {
	var b strings.Builder
	for i, m := range msgs {
		role, _ := m["role"].(string)
		text := ""
		switch c := m["content"].(type) {
		case string:
			text = c
		case []any:
			for _, part := range c {
				if pm, ok := part.(map[string]any); ok {
					if t, ok := pm["text"].(string); ok {
						text += t + "\n"
					}
				}
			}
		}
		if role == "user" || role == "tool" {
			b.WriteString(text)
			b.WriteString("\n")
		}
		if role == "user" {
			last = text
			lastIsUser = i == len(msgs)-1
		}
	}
	return b.String(), last, lastIsUser
}

// streamCapture collects the redacted text of a streamed reply so it can be
// cached. Multi-choice and tool-call streams are not cached.
type streamCapture struct {
	text   strings.Builder
	finish string
	bad    bool
}

func (c *streamCapture) body(modelName string, u provider.Usage) []byte {
	if c.bad || c.finish != "stop" {
		return nil
	}
	b, _ := json.Marshal(map[string]any{"object": "chat.completion", "model": modelName,
		"choices": []any{map[string]any{"index": 0, "finish_reason": c.finish,
			"message": map[string]any{"role": "assistant", "content": c.text.String()}}},
		"usage": map[string]any{"prompt_tokens": u.PromptTokens, "completion_tokens": u.CompletionTokens,
			"total_tokens": u.PromptTokens + u.CompletionTokens}})
	return b
}

// streamChat relays a streamed reply, restoring placeholders that may be
// split across chunks. Headers are sent lazily, so an upstream error before
// the first chunk still becomes a proper HTTP error status.
func (s *Server) streamChat(w http.ResponseWriter, ctx context.Context, prov provider.Provider, req *provider.Request,
	vault *pii.Vault, modelName string, rec *audit.Record, capt *streamCapture, fp flow.Policy) (provider.Usage, error) {
	flusher, _ := w.(http.Flusher)
	started := false
	content := map[int]*pii.StreamRestorer{}
	toolArgs := map[string]*pii.StreamRestorer{}
	// With tool rules, a tool call's arguments are held until the call is
	// complete, checked, then sent in one piece (arguments are machine input,
	// so holding them costs the user nothing).
	type heldCall struct {
		choice, index int
		name          string
		args          strings.Builder
	}
	var held []*heldCall
	heldByKey := map[string]*heldCall{}
	var flowDecs []flow.Decision
	flowBlocked := false
	var lastIDForFlow any
	flushHeld := func(choice int, sendFn func(map[string]any) error) {
		var calls []any
		rest := held[:0]
		for _, h := range held {
			if h.choice != choice {
				rest = append(rest, h)
				continue
			}
			args, d, b := fp.Apply(h.name, h.args.String(), vault)
			flowDecs = append(flowDecs, d...)
			if b {
				flowBlocked = true
				continue
			}
			calls = append(calls, map[string]any{"index": h.index, "function": map[string]any{"arguments": args}})
		}
		held = rest
		if len(calls) > 0 && !flowBlocked {
			sendFn(map[string]any{"id": lastIDForFlow, "object": "chat.completion.chunk", "model": modelName,
				"choices": []any{map[string]any{"index": choice, "delta": map[string]any{"tool_calls": calls}, "finish_reason": nil}}})
		}
	}
	restorer := func(m map[int]*pii.StreamRestorer, i int) *pii.StreamRestorer {
		if m[i] == nil {
			m[i] = pii.NewStreamRestorer(vault)
		}
		return m[i]
	}
	send := func(chunk map[string]any) error {
		if !started {
			started = true
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			w.Header().Set("X-Accel-Buffering", "no")
			w.WriteHeader(http.StatusOK)
			rec.Status, rec.Outcome = http.StatusOK, "ok"
		}
		b, err := json.Marshal(chunk)
		if err != nil {
			return err
		}
		if _, err := fmt.Fprintf(w, "data: %s\n\n", b); err != nil {
			return err
		}
		if flusher != nil {
			flusher.Flush()
		}
		return nil
	}
	var lastID any
	u, err := prov.ChatStream(ctx, req, func(chunk map[string]any) error {
		chunk["model"] = modelName
		lastID = chunk["id"]
		lastIDForFlow = chunk["id"]
		choices, _ := chunk["choices"].([]any)
		for _, c := range choices {
			cm, _ := c.(map[string]any)
			idx := 0
			if f, ok := cm["index"].(float64); ok {
				idx = int(f)
			} else if n, ok := cm["index"].(int); ok {
				idx = n
			}
			if cm["finish_reason"] != nil && len(held) > 0 {
				flushHeld(idx, send)
			}
			delta, _ := cm["delta"].(map[string]any)
			if delta == nil {
				if capt != nil {
					if fr, ok := cm["finish_reason"].(string); ok {
						capt.finish = fr
					}
				}
				continue
			}
			if capt != nil {
				if idx != 0 || delta["tool_calls"] != nil {
					capt.bad = true
				}
				if fr, ok := cm["finish_reason"].(string); ok {
					capt.finish = fr
				}
			}
			if text, ok := delta["content"].(string); ok {
				if capt != nil {
					capt.text.WriteString(text) // redacted form, before restore
				}
				delta["content"] = restorer(content, idx).Push(text)
			}
			if calls, ok := delta["tool_calls"].([]any); ok {
				for _, call := range calls {
					callm, _ := call.(map[string]any)
					fn, _ := callm["function"].(map[string]any)
					key := fmt.Sprintf("%d/%v", idx, callm["index"])
					if !fp.Empty() {
						h := heldByKey[key]
						if h == nil {
							ci := 0
							if f, ok := callm["index"].(float64); ok {
								ci = int(f)
							}
							h = &heldCall{choice: idx, index: ci}
							heldByKey[key] = h
							held = append(held, h)
						}
						if n, ok := fn["name"].(string); ok && n != "" {
							h.name = n
						}
						if args, ok := fn["arguments"].(string); ok {
							h.args.WriteString(args)
							fn["arguments"] = ""
						}
						continue
					}
					if args, ok := fn["arguments"].(string); ok {
						if toolArgs[key] == nil {
							toolArgs[key] = pii.NewStreamRestorer(vault)
						}
						fn["arguments"] = toolArgs[key].Push(args)
					}
				}
			}
			if cm["finish_reason"] != nil { // end of this choice: release anything held back
				if rest := restorer(content, idx).Flush(); rest != "" {
					s, _ := delta["content"].(string)
					delta["content"] = s + rest
				}
			}
		}
		return send(chunk)
	})
	if !started && err != nil {
		return u, err
	}
	for len(held) > 0 { // stream ended without finish_reason
		flushHeld(held[0].choice, send)
	}
	recordFlows(nil, rec, flowDecs)
	if flowBlocked {
		rec.Outcome, rec.Error = "blocked_flow", flowBlockedMessage(flowDecs)
		b, _ := json.Marshal(map[string]any{"error": map[string]any{"message": flowBlockedMessage(flowDecs),
			"type": "data_flow_violation", "code": "data_flow_violation"}})
		fmt.Fprintf(w, "data: %s\n\n", b)
	}
	// Anything still held (stream ended without finish_reason).
	for idx, sr := range content {
		if rest := sr.Flush(); rest != "" {
			send(map[string]any{"id": lastID, "object": "chat.completion.chunk", "model": modelName,
				"choices": []any{map[string]any{"index": idx, "delta": map[string]any{"content": rest}, "finish_reason": nil}}})
		}
	}
	if err != nil {
		b, _ := json.Marshal(map[string]any{"error": map[string]any{"message": err.Error(), "type": "upstream_error"}})
		fmt.Fprintf(w, "data: %s\n\n", b)
	}
	fmt.Fprint(w, "data: [DONE]\n\n")
	if flusher != nil {
		flusher.Flush()
	}
	return u, err
}

// ---------------- other endpoints ----------------

func (s *Server) models(w http.ResponseWriter, r *http.Request) {
	key, ok := s.authenticate(r)
	if !ok {
		apiError(w, http.StatusUnauthorized, "invalid_api_key", "missing or invalid API key")
		return
	}
	var data []any
	for _, m := range s.cfg.Models {
		if key.Allows(m.Name) {
			data = append(data, map[string]any{"id": m.Name, "object": "model", "owned_by": m.Provider})
		}
	}
	for _, rt := range s.cfg.Routes {
		if key.Allows(rt.Name) {
			data = append(data, map[string]any{"id": rt.Name, "object": "model", "owned_by": "pahara-router"})
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": data})
}

// scan shows what the gateway would do with a text: useful for demos and for
// teams tuning their policy. It returns entity types and spans, never logs text.
func (s *Server) scan(w http.ResponseWriter, r *http.Request) {
	key, ok := s.authenticate(r)
	if !ok {
		apiError(w, http.StatusUnauthorized, "invalid_api_key", "missing or invalid API key")
		return
	}
	var in struct {
		Text string `json:"text"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, maxBody)).Decode(&in); err != nil {
		apiError(w, http.StatusBadRequest, "invalid_request_error", "body must be {\"text\": \"...\"}")
		return
	}
	v := pii.NewVaultStyle(pii.Style(s.cfg.Policies[key.Policy].PlaceholderStyle))
	clean := guard.StripHidden(in.Text)
	red, err := s.redactors[key.Policy].Redact(clean, v)
	inj := s.scanner.Scan(in.Text, false)
	out := map[string]any{"redacted": red, "pii": piiCounts(v), "injection": inj}
	if r.URL.Query().Get("spans") == "1" {
		// byte offsets into the text after invisible characters are removed;
		// "text_changed" says whether that differs from the input
		ents := []map[string]any{}
		for _, e := range s.redactors[key.Policy].Entities(clean) {
			ents = append(ents, map[string]any{"type": e.Type, "start": e.Start, "end": e.End})
		}
		out["entities"], out["text_changed"] = ents, clean != in.Text
	}
	if err != nil {
		out["blocked"] = err.Error()
		delete(out, "redacted")
	}
	writeJSON(w, http.StatusOK, out)
}

func (s *Server) adminUsage(w http.ResponseWriter, r *http.Request) {
	if !s.isAdmin(r) {
		apiError(w, http.StatusUnauthorized, "unauthorized", "admin key required")
		return
	}
	rows, err := s.ledger.Summary(r.URL.Query().Get("month"))
	if err != nil {
		apiError(w, http.StatusInternalServerError, "server_error", err.Error())
		return
	}
	var budgets []any
	for _, k := range s.cfg.Keys {
		budgets = append(budgets, map[string]any{"key_id": k.ID, "team": k.Team, "spent_usd": s.ledger.Spent(k.ID),
			"budget_usd": k.MonthlyBudgetUSD})
	}
	writeJSON(w, http.StatusOK, map[string]any{"by_team_model": rows, "budgets": budgets})
}

func (s *Server) adminVerify(w http.ResponseWriter, r *http.Request) {
	if !s.isAdmin(r) {
		apiError(w, http.StatusUnauthorized, "unauthorized", "admin key required")
		return
	}
	if err := s.audit.Flush(); err != nil {
		apiError(w, http.StatusInternalServerError, "server_error", err.Error())
		return
	}
	n, err := audit.VerifyFile(s.auditPath)
	out := map[string]any{"records": n, "intact": err == nil}
	if err != nil {
		out["error"] = err.Error()
	}
	writeJSON(w, http.StatusOK, out)
}
