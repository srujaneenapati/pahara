// Package config loads the gateway's YAML configuration.
package config

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"github.com/srujaneenapati/pahara/internal/flow"
	"os"
	"regexp"
	"strings"

	"gopkg.in/yaml.v3"

	"github.com/srujaneenapati/pahara/internal/pii"
)

type Config struct {
	Listen        string                    `yaml:"listen"`
	MetricsListen string                    `yaml:"metrics_listen"`
	DataDir       string                    `yaml:"data_dir"`
	AdminKey      string                    `yaml:"admin_key"`
	AdminKeyEnv   string                    `yaml:"admin_key_env"`
	Providers     map[string]ProviderConfig `yaml:"providers"`
	Models        []ModelConfig             `yaml:"models"`
	Keys          []KeyConfig               `yaml:"keys"`
	Policies      map[string]PolicyConfig   `yaml:"policies"`
	MLDetector    MLDetectorConfig          `yaml:"ml_detector"`
	Cache         CacheConfig               `yaml:"cache"`
	Compliance    ComplianceConfig          `yaml:"compliance"`
	Routes        []RouteConfig             `yaml:"routes"`
}

// ComplianceConfig: DPDP-oriented retention, lookup and alerting.
type ComplianceConfig struct {
	// RetentionDays: usage rows, fingerprints and audit records older than
	// this are erased daily. DPDP Rules 2025 (Rules 6 and 8(3)) require
	// processing logs to be kept for at least one year, then erased unless
	// another law needs longer. Default 365; 0 or less keeps everything.
	RetentionDays int `yaml:"retention_days"`
	// LookupKeyEnv names the environment variable holding the secret for
	// identifier fingerprints (data-principal lookups). Unset = feature off.
	LookupKeyEnv string `yaml:"lookup_key_env"`
	// AlertWebhook receives a JSON POST when a team's personal-data volume
	// spikes (today >= AnomalyFactor x its 7-day daily average, and at least
	// AnomalyMin more detections).
	AlertWebhook  string  `yaml:"alert_webhook"`
	AnomalyFactor float64 `yaml:"anomaly_factor"`
	AnomalyMin    int     `yaml:"anomaly_min"`
	// Warnings collects advisory messages from validation (not errors).
	Warnings []string `yaml:"-"`
}

// CacheConfig controls reply caching. Entries hold redacted text only.
type CacheConfig struct {
	Enabled    bool   `yaml:"enabled"`
	TTLSeconds int    `yaml:"ttl_seconds"`
	MaxEntries int    `yaml:"max_entries"`
	Scope      string `yaml:"scope"` // "team" (default): teams never share cached replies; "global"
	// Nondeterministic also caches requests with temperature > 0 (off by
	// default: those clients expect varied answers).
	Nondeterministic bool                `yaml:"cache_nondeterministic"`
	Semantic         SemanticCacheConfig `yaml:"semantic"`
}

type SemanticCacheConfig struct {
	Enabled    bool    `yaml:"enabled"`
	Threshold  float64 `yaml:"threshold"` // cosine similarity, default 0.95
	MaxEntries int     `yaml:"max_entries"`
	EmbedURL   string  `yaml:"embed_url"` // default: ml_detector.url
	TimeoutMS  int     `yaml:"timeout_ms"`
}

// RouteConfig defines a virtual model: requests to Name go to Cheap unless
// the complexity score reaches Threshold, then to Strong. Each falls back to
// the other if its provider fails.
type RouteConfig struct {
	Name      string  `yaml:"name"`
	Cheap     string  `yaml:"cheap"`
	Strong    string  `yaml:"strong"`
	Threshold float64 `yaml:"threshold"`
	// Learned uses the router trained on real prompts (ml/train_router.py),
	// served by the ML sidecar's /route; Threshold is then the probability
	// that the cheap model fails (default 0.5). Falls back to the heuristic
	// if the sidecar is unreachable.
	Learned   bool   `yaml:"learned"`
	RouterURL string `yaml:"router_url"` // default: ml_detector.url
	TimeoutMS int    `yaml:"timeout_ms"`
}

// MLDetectorConfig points at the name/address model service (ml/serve.py).
type MLDetectorConfig struct {
	URL       string  `yaml:"url"`
	TimeoutMS int     `yaml:"timeout_ms"`
	MinScore  float64 `yaml:"min_score"`
	// FailOpen: if the service is down, continue with pattern detection only
	// (true) or block requests for policies that use ML (false).
	FailOpen bool `yaml:"fail_open"`
}

type ProviderConfig struct {
	Type      string `yaml:"type"` // openai | anthropic | mock
	BaseURL   string `yaml:"base_url"`
	APIKey    string `yaml:"api_key"`
	APIKeyEnv string `yaml:"api_key_env"`
	TimeoutS  int    `yaml:"timeout_seconds"`
}

func (p ProviderConfig) Key() string {
	if p.APIKeyEnv != "" {
		return os.Getenv(p.APIKeyEnv)
	}
	return p.APIKey
}

type ModelConfig struct {
	Name          string  `yaml:"name"`     // what clients ask for
	Provider      string  `yaml:"provider"` // key into Providers
	Upstream      string  `yaml:"upstream"` // model id at the provider (default: Name)
	InputPerMTok  float64 `yaml:"input_per_mtok"`
	OutputPerMTok float64 `yaml:"output_per_mtok"`
	// Fallbacks are tried in order if this model's provider fails (5xx,
	// timeout, rate limited) before any reply has been sent.
	Fallbacks []string `yaml:"fallbacks"`
}

func (m ModelConfig) UpstreamModel() string {
	if m.Upstream != "" {
		return m.Upstream
	}
	return m.Name
}

func (m ModelConfig) Cost(promptTokens, completionTokens int) float64 {
	return (float64(promptTokens)*m.InputPerMTok + float64(completionTokens)*m.OutputPerMTok) / 1e6
}

type KeyConfig struct {
	ID               string   `yaml:"id"`
	Key              string   `yaml:"key"`        // plaintext (dev only)
	KeySHA256        string   `yaml:"key_sha256"` // preferred: hex sha256 of the key
	Team             string   `yaml:"team"`
	MonthlyBudgetUSD float64  `yaml:"monthly_budget_usd"` // 0 = unlimited
	AllowedModels    []string `yaml:"allowed_models"`     // empty = all
	Policy           string   `yaml:"policy"`
	RequestsPerMin   int      `yaml:"requests_per_minute"` // 0 = unlimited
	TokensPerMin     int      `yaml:"tokens_per_minute"`   // estimated input tokens; 0 = unlimited
}

func (k KeyConfig) Hash() string {
	if k.KeySHA256 != "" {
		return strings.ToLower(k.KeySHA256)
	}
	return HashKey(k.Key)
}

func (k KeyConfig) Allows(model string) bool {
	if len(k.AllowedModels) == 0 {
		return true
	}
	for _, m := range k.AllowedModels {
		if m == model {
			return true
		}
	}
	return false
}

func HashKey(key string) string {
	h := sha256.Sum256([]byte(key))
	return hex.EncodeToString(h[:])
}

// ToolRuleConfig limits which personal data an agent's tool calls may carry.
//
//	tool_rules:
//	  - tools: ["send_email", "*_email"]
//	    deny: [AADHAAR, PAN, PATIENT_ID]      # or ["*"] for every type
//	    unless_arg: {name: to, matches: "@sahyadribank\\.com$"}
//	    action: withhold                       # or block
type ToolRuleConfig struct {
	Tools     []string `yaml:"tools"`
	Deny      []string `yaml:"deny"`
	UnlessArg struct {
		Name    string `yaml:"name"`
		Matches string `yaml:"matches"`
	} `yaml:"unless_arg"`
	Action string `yaml:"action"`
}

type PolicyConfig struct {
	ToolRules     []ToolRuleConfig  `yaml:"tool_rules"`
	DefaultAction string            `yaml:"default_action"`
	Types         map[string]string `yaml:"types"`
	MinScore      float64           `yaml:"min_score"`
	// Injection: off | flag | block. Threshold in [0,1], default 0.7.
	Injection          string  `yaml:"injection"`
	InjectionThreshold float64 `yaml:"injection_threshold"`
	// NoCache turns caching off for this policy (e.g. for teams whose answers
	// must always be freshly generated).
	NoCache bool `yaml:"no_cache"`
	// ML enables the name/address model for this policy (needs ml_detector.url).
	ML bool `yaml:"ml"`
	// MLMode picks the detector-service mode: "balanced" (default: fewer false
	// alarms, faster) or "high_recall" (catches more, over-redacts more).
	MLMode string `yaml:"ml_mode"`
	// PlaceholderStyle: "token" ([[PAN_1]] + system note, default) or
	// "synthetic" (realistic fake values, no note; best for small models).
	PlaceholderStyle string `yaml:"placeholder_style"`
	// SystemNote controls the note added when placeholders are present:
	// "" = built-in neutral note, "off" = no note, anything else = custom text.
	SystemNote string `yaml:"system_note"`
}

// Note returns the system note to add, or "" for none.
func (p PolicyConfig) Note(def string) string {
	switch p.SystemNote {
	case "":
		return def
	case "off":
		return ""
	}
	return p.SystemNote
}

func (p PolicyConfig) PII() pii.Policy {
	out := pii.Policy{Default: pii.Action(p.DefaultAction), Types: map[pii.Type]pii.Action{}, MinScore: p.MinScore}
	if out.Default == "" {
		out.Default = pii.ActionRedact
	}
	if out.MinScore == 0 {
		out.MinScore = 0.5
	}
	for t, a := range p.Types {
		out.Types[pii.Type(strings.ToUpper(t))] = pii.Action(a)
	}
	return out
}

func Load(path string) (*Config, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var c Config
	if err := yaml.Unmarshal(b, &c); err != nil {
		return nil, fmt.Errorf("parse %s: %w", path, err)
	}
	return &c, c.Validate()
}

func (c *Config) Validate() error {
	if c.Listen == "" {
		c.Listen = ":8080"
	}
	if d := os.Getenv("PAHARA_DATA_DIR"); d != "" {
		c.DataDir = d
	}
	if c.DataDir == "" {
		c.DataDir = "./data"
	}
	if c.AdminKeyEnv != "" {
		c.AdminKey = os.Getenv(c.AdminKeyEnv)
	}
	if c.Policies == nil {
		c.Policies = map[string]PolicyConfig{}
	}
	if _, ok := c.Policies["default"]; !ok {
		c.Policies["default"] = PolicyConfig{Types: map[string]string{"SECRET": "block", "CARD": "block"}, Injection: "flag"}
	}
	valid := map[pii.Action]bool{pii.ActionRedact: true, pii.ActionMask: true, pii.ActionBlock: true, pii.ActionAllow: true}
	for name, p := range c.Policies {
		pp := p.PII()
		if !valid[pp.Default] {
			return fmt.Errorf("policy %q: bad default_action %q", name, p.DefaultAction)
		}
		for t, a := range pp.Types {
			if !valid[a] {
				return fmt.Errorf("policy %q: bad action %q for %s", name, a, t)
			}
		}
		switch p.Injection {
		case "", "off", "flag", "block":
		default:
			return fmt.Errorf("policy %q: injection must be off|flag|block", name)
		}
		switch p.PlaceholderStyle {
		case "", "token", "synthetic":
		default:
			return fmt.Errorf("policy %q: placeholder_style must be token|synthetic", name)
		}
		if _, err := p.Flow(); err != nil {
			return fmt.Errorf("policy %q: %v", name, err)
		}
	}
	for name, p := range c.Policies {
		if p.ML && c.MLDetector.URL == "" {
			return fmt.Errorf("policy %q has ml: true but ml_detector.url is not set", name)
		}
	}
	names := map[string]bool{}
	for _, m := range c.Models {
		if _, ok := c.Providers[m.Provider]; !ok {
			return fmt.Errorf("model %q: unknown provider %q", m.Name, m.Provider)
		}
		if names[m.Name] {
			return fmt.Errorf("duplicate model %q", m.Name)
		}
		names[m.Name] = true
	}
	for _, m := range c.Models {
		for _, f := range m.Fallbacks {
			if !names[f] {
				return fmt.Errorf("model %q: fallback %q is not a configured model", m.Name, f)
			}
		}
	}
	for i, rt := range c.Routes {
		if rt.Name == "" || names[rt.Name] {
			return fmt.Errorf("route %d: needs a name that is not also a model name", i)
		}
		if !names[rt.Cheap] || !names[rt.Strong] {
			return fmt.Errorf("route %q: cheap %q and strong %q must be configured models", rt.Name, rt.Cheap, rt.Strong)
		}
		if rt.Learned && rt.RouterURL == "" {
			if c.MLDetector.URL == "" {
				return fmt.Errorf("route %q: learned routing needs router_url (or ml_detector.url)", rt.Name)
			}
			c.Routes[i].RouterURL = c.MLDetector.URL
		}
	}
	if c.Cache.Semantic.Enabled && c.Cache.Semantic.EmbedURL == "" {
		if c.MLDetector.URL == "" {
			return fmt.Errorf("cache.semantic needs embed_url (or ml_detector.url)")
		}
		c.Cache.Semantic.EmbedURL = c.MLDetector.URL
	}
	if c.Cache.Scope == "" {
		c.Cache.Scope = "team"
	}
	cc := &c.Compliance
	if cc.RetentionDays == 0 {
		cc.RetentionDays = 365
	}
	if cc.RetentionDays > 0 && cc.RetentionDays < 365 {
		cc.Warnings = append(cc.Warnings, fmt.Sprintf("compliance.retention_days is %d: DPDP Rules 2025 require processing logs to be kept for at least one year", cc.RetentionDays))
	}
	if cc.AnomalyFactor == 0 {
		cc.AnomalyFactor = 3
	}
	if cc.AnomalyMin == 0 {
		cc.AnomalyMin = 20
	}
	for i, k := range c.Keys {
		if k.Key == "" && k.KeySHA256 == "" {
			return fmt.Errorf("key %d (%s): needs key or key_sha256", i, k.ID)
		}
		if k.Team == "" {
			return fmt.Errorf("key %d (%s): needs a team", i, k.ID)
		}
		if k.Policy == "" {
			c.Keys[i].Policy = "default"
		} else if _, ok := c.Policies[k.Policy]; !ok {
			return fmt.Errorf("key %s: unknown policy %q", k.ID, k.Policy)
		}
		if k.ID == "" {
			c.Keys[i].ID = fmt.Sprintf("key-%d", i)
		}
	}
	for name, p := range c.Providers {
		switch p.Type {
		case "openai", "anthropic", "mock":
		default:
			return fmt.Errorf("provider %q: type must be openai|anthropic|mock", name)
		}
	}
	return nil
}

func (c *Config) Model(name string) (ModelConfig, bool) {
	for _, m := range c.Models {
		if m.Name == name {
			return m, true
		}
	}
	return ModelConfig{}, false
}

// Route returns the route with this name, if any.
func (c *Config) Route(name string) (RouteConfig, bool) {
	for _, r := range c.Routes {
		if r.Name == name {
			return r, true
		}
	}
	return RouteConfig{}, false
}

// Chain is a model followed by its fallbacks (one level, duplicates removed).
func (c *Config) Chain(name string) []ModelConfig {
	var out []ModelConfig
	seen := map[string]bool{}
	add := func(n string) {
		if m, ok := c.Model(n); ok && !seen[n] {
			seen[n] = true
			out = append(out, m)
		}
	}
	add(name)
	if m, ok := c.Model(name); ok {
		for _, f := range m.Fallbacks {
			add(f)
		}
	}
	return out
}

// Flow builds the data-flow policy for tool calls.
func (p PolicyConfig) Flow() (flow.Policy, error) {
	known := map[pii.Type]bool{}
	for _, t := range pii.AllTypes {
		known[t] = true
	}
	var fp flow.Policy
	for i, r := range p.ToolRules {
		if len(r.Tools) == 0 {
			return fp, fmt.Errorf("tool_rules[%d]: tools is empty", i)
		}
		rule := flow.Rule{Tools: r.Tools, Action: flow.Action(r.Action)}
		switch rule.Action {
		case "":
			rule.Action = flow.Withhold
		case flow.Withhold, flow.Block:
		default:
			return fp, fmt.Errorf("tool_rules[%d]: action must be withhold or block", i)
		}
		for _, d := range r.Deny {
			if d == "*" {
				rule.All = true
				continue
			}
			t := pii.Type(strings.ToUpper(d))
			if !known[t] {
				return fp, fmt.Errorf("tool_rules[%d]: unknown type %q", i, d)
			}
			rule.Deny = append(rule.Deny, t)
		}
		if !rule.All && len(rule.Deny) == 0 {
			return fp, fmt.Errorf("tool_rules[%d]: deny is empty", i)
		}
		if r.UnlessArg.Name != "" {
			re, err := regexp.Compile(r.UnlessArg.Matches)
			if err != nil || r.UnlessArg.Matches == "" {
				return fp, fmt.Errorf("tool_rules[%d]: unless_arg.matches must be a valid regular expression", i)
			}
			rule.UnlessArg, rule.UnlessRe = r.UnlessArg.Name, re
		}
		fp.Rules = append(fp.Rules, rule)
	}
	return fp, nil
}
