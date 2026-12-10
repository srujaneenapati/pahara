package cache

import (
	"math"
	"regexp"
	"strings"
	"sync"
	"time"
)

// Semantic finds a cached reply for a question that MEANS the same as an
// earlier one ("how do I reset my password" ~ "forgot password, what now?").
//
// Reusing an answer for a merely similar question is dangerous ("refund for
// order 123" vs "order 124"), so a match also requires:
//   - the same conversation before the last user message (context hash),
//   - the same numbers, placeholders and contrast keywords (guard; see keywords.go),
//   - the same scope and requested model,
//   - cosine similarity of the embeddings >= Threshold.
type Semantic struct {
	mu        sync.RWMutex
	entries   []semEntry
	max       int
	ttl       time.Duration
	Threshold float64
	hits      int64
	misses    int64
}

type semEntry struct {
	vec   []float32
	scope string
	model string
	ctx   string
	guard string
	e     *Entry
}

func NewSemantic(maxEntries int, ttl time.Duration, threshold float64) *Semantic {
	if maxEntries <= 0 {
		maxEntries = 5000
	}
	if threshold == 0 {
		threshold = 0.90 // see ml/eval_semantic.py
	}
	return &Semantic{max: maxEntries, ttl: ttl, Threshold: threshold}
}

var (
	numberRe = regexp.MustCompile(`\d+(?:[.,]\d+)*`)
	holderRe = regexp.MustCompile(`\[\[[A-Z_]+_\d+\]\]`)
)

// Guard is the part of a question that must match exactly: its numbers and
// placeholders in order of appearance, and its contrast keywords.
func Guard(question string) string {
	var parts []string
	holders := holderRe.FindAllString(question, -1)
	plain := holderRe.ReplaceAllString(question, " ") // "[[PAN_1]]" contains a digit that is not a number
	for _, m := range numberRe.FindAllString(plain, -1) {
		parts = append(parts, strings.NewReplacer(",", "", ".", "").Replace(m))
	}
	parts = append(parts, holders...)
	return strings.Join(parts, "|") + "#" + Keywords(plain)
}

func Normalize(v []float32) []float32 {
	var n float64
	for _, x := range v {
		n += float64(x) * float64(x)
	}
	n = math.Sqrt(n)
	if n == 0 {
		return v
	}
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = float32(float64(x) / n)
	}
	return out
}

func dot(a, b []float32) float64 {
	if len(a) != len(b) {
		return -1
	}
	var s float64
	for i := range a {
		s += float64(a[i]) * float64(b[i])
	}
	return s
}

// Lookup returns the best entry above the threshold that also passes the
// exact checks, and its similarity.
func (s *Semantic) Lookup(vec []float32, scope, model, ctx, guard string) (*Entry, float64, bool) {
	s.mu.RLock()
	best, bestSim := -1, -1.0
	now := time.Now()
	for i, e := range s.entries {
		if e.scope != scope || e.model != model || e.ctx != ctx || e.guard != guard {
			continue
		}
		if s.ttl > 0 && now.Sub(e.e.Created) > s.ttl {
			continue
		}
		if sim := dot(vec, e.vec); sim > bestSim {
			best, bestSim = i, sim
		}
	}
	var hit *Entry
	if best >= 0 && bestSim >= s.Threshold {
		hit = s.entries[best].e
	}
	s.mu.RUnlock()
	s.mu.Lock()
	if hit != nil {
		s.hits++
	} else {
		s.misses++
	}
	s.mu.Unlock()
	return hit, bestSim, hit != nil
}

func (s *Semantic) Add(vec []float32, scope, model, ctx, guard string, e *Entry) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.entries = append(s.entries, semEntry{vec: vec, scope: scope, model: model, ctx: ctx, guard: guard, e: e})
	if len(s.entries) > s.max { // drop the oldest
		s.entries = append([]semEntry(nil), s.entries[len(s.entries)-s.max:]...)
	}
}

func (s *Semantic) Len() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.entries)
}

func (s *Semantic) Stats() (hits, misses int64) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.hits, s.misses
}
