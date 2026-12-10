package router

import (
	"math"
	"sync"
	"time"
)

// Limiter is a per-key token bucket for requests per minute and (estimated)
// tokens per minute. A zero limit means unlimited.
type Limiter struct {
	mu      sync.Mutex
	buckets map[string]*bucket
	now     func() time.Time
}

type bucket struct {
	req, tok float64
	last     time.Time
}

func NewLimiter() *Limiter {
	return &Limiter{buckets: map[string]*bucket{}, now: time.Now}
}

// Allow reserves one request and `tokens` tokens for key. If refused, it
// returns how long until the request would fit.
func (l *Limiter) Allow(key string, rpm, tpm int, tokens int) (bool, time.Duration) {
	if rpm <= 0 && tpm <= 0 {
		return true, 0
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	now := l.now()
	b, ok := l.buckets[key]
	if !ok {
		b = &bucket{req: float64(rpm), tok: float64(tpm), last: now}
		l.buckets[key] = b
	}
	el := now.Sub(b.last).Minutes()
	b.last = now
	if rpm > 0 {
		b.req = math.Min(float64(rpm), b.req+el*float64(rpm))
	}
	if tpm > 0 {
		b.tok = math.Min(float64(tpm), b.tok+el*float64(tpm))
	}
	var wait time.Duration
	if rpm > 0 && b.req < 1 {
		wait = time.Duration((1 - b.req) / float64(rpm) * float64(time.Minute))
	}
	if tpm > 0 && float64(tokens) > b.tok {
		if float64(tokens) > float64(tpm) {
			return false, time.Minute // bigger than the whole per-minute allowance
		}
		w := time.Duration((float64(tokens) - b.tok) / float64(tpm) * float64(time.Minute))
		if w > wait {
			wait = w
		}
	}
	if wait > 0 {
		return false, wait
	}
	if rpm > 0 {
		b.req--
	}
	if tpm > 0 {
		b.tok -= float64(tokens)
	}
	return true, 0
}

// Adjust corrects the token estimate once the real usage is known.
func (l *Limiter) Adjust(key string, tpm int, estimated, actual int) {
	if tpm <= 0 {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if b, ok := l.buckets[key]; ok {
		b.tok = math.Min(float64(tpm), b.tok+float64(estimated-actual))
	}
}
