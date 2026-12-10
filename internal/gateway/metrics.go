package gateway

import (
	"sync/atomic"

	"github.com/srujaneenapati/pahara/internal/pii"
	"time"

	"github.com/prometheus/client_golang/prometheus"

	"github.com/srujaneenapati/pahara/internal/audit"
)

type metrics struct {
	requests  *prometheus.CounterVec
	pii       *prometheus.CounterVec
	tokens    *prometheus.CounterVec
	cost      *prometheus.CounterVec
	latency   *prometheus.HistogramVec
	overhead  prometheus.Histogram
	injection prometheus.Histogram
	cacheHits *prometheus.CounterVec
	saved     *prometheus.CounterVec
	fallbacks prometheus.Counter
}

var registered *metrics

// currentML is the running server's detector health, read by the metrics.
var currentML atomic.Pointer[pii.MLHealth]

func newMetrics() *metrics {
	if registered != nil { // tests create several servers in one process
		return registered
	}
	m := &metrics{
		requests: prometheus.NewCounterVec(prometheus.CounterOpts{Name: "pahara_requests_total",
			Help: "Requests by team, model and outcome"}, []string{"team", "model", "outcome"}),
		pii: prometheus.NewCounterVec(prometheus.CounterOpts{Name: "pahara_pii_detections_total",
			Help: "Personal-data detections by type"}, []string{"type"}),
		tokens: prometheus.NewCounterVec(prometheus.CounterOpts{Name: "pahara_tokens_total",
			Help: "Tokens by team, model and kind"}, []string{"team", "model", "kind"}),
		cost: prometheus.NewCounterVec(prometheus.CounterOpts{Name: "pahara_cost_usd_total",
			Help: "Spend in USD by team and model"}, []string{"team", "model"}),
		latency: prometheus.NewHistogramVec(prometheus.HistogramOpts{Name: "pahara_request_duration_seconds",
			Help: "End-to-end request latency", Buckets: prometheus.ExponentialBuckets(0.005, 2, 14)}, []string{"outcome"}),
		overhead: prometheus.NewHistogram(prometheus.HistogramOpts{Name: "pahara_gateway_overhead_seconds",
			Help: "Time spent in the gateway itself (excluding the upstream call)", Buckets: prometheus.ExponentialBuckets(0.0001, 2, 14)}),
		cacheHits: prometheus.NewCounterVec(prometheus.CounterOpts{Name: "pahara_cache_hits_total",
			Help: "Requests answered from the cache"}, []string{"team", "kind"}),
		saved: prometheus.NewCounterVec(prometheus.CounterOpts{Name: "pahara_saved_usd_total",
			Help: "Provider cost avoided by the cache"}, []string{"team"}),
		fallbacks: prometheus.NewCounter(prometheus.CounterOpts{Name: "pahara_fallbacks_total",
			Help: "Provider failures recovered by falling back to another model"}),
		injection: prometheus.NewHistogram(prometheus.HistogramOpts{Name: "pahara_injection_score",
			Help: "Prompt-injection score of requests", Buckets: []float64{0.1, 0.3, 0.5, 0.7, 0.9, 1}}),
	}
	prometheus.MustRegister(m.requests, m.pii, m.tokens, m.cost, m.latency, m.overhead, m.injection,
		m.cacheHits, m.saved, m.fallbacks,
		prometheus.NewGaugeFunc(prometheus.GaugeOpts{Name: "pahara_ml_detector_up",
			Help: "1 if the last call to the name/address detector succeeded (or none is configured), 0 if it failed"},
			func() float64 {
				if h := currentML.Load(); h != nil && !h.Up() {
					return 0
				}
				return 1
			}),
		prometheus.NewCounterFunc(prometheus.CounterOpts{Name: "pahara_ml_fail_open_requests_total",
			Help: "Requests sent on WITHOUT name/address detection because the ML detector failed (fail-open)"},
			func() float64 {
				if h := currentML.Load(); h != nil {
					return float64(h.FailOpenRequests())
				}
				return 0
			}))
	registered = m
	return m
}

func (m *metrics) observe(r audit.Record, total, upstream time.Duration) {
	m.requests.WithLabelValues(r.Team, r.Model, r.Outcome).Inc()
	for t, n := range r.PII {
		m.pii.WithLabelValues(t).Add(float64(n))
	}
	if r.PromptTokens > 0 {
		m.tokens.WithLabelValues(r.Team, r.Model, "prompt").Add(float64(r.PromptTokens))
		m.tokens.WithLabelValues(r.Team, r.Model, "completion").Add(float64(r.CompletionTokens))
		m.cost.WithLabelValues(r.Team, r.Model).Add(r.CostUSD)
	}
	m.latency.WithLabelValues(r.Outcome).Observe(total.Seconds())
	m.overhead.Observe((total - upstream).Seconds())
	m.injection.Observe(r.InjectionScore)
	if r.Cache != "" {
		m.cacheHits.WithLabelValues(r.Team, r.Cache).Inc()
		m.saved.WithLabelValues(r.Team).Add(r.SavedUSD)
	}
	if r.Fallbacks > 0 {
		m.fallbacks.Add(float64(r.Fallbacks))
	}
}
