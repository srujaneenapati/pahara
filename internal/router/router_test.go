package router

import (
	"strings"
	"testing"
	"time"
)

func TestRoutingDecisions(t *testing.T) {
	cheap := []string{
		"What are your branch timings on Saturday?",
		"Translate 'thank you for waiting' into Hindi.",
		"Hi, is my refund processed?",
		"Summarize in one line: the customer wants a duplicate statement.",
		"Rephrase this politely: send the documents today.",
	}
	strong := []string{
		"Compare these two loan offers and explain the trade-offs step by step, including the effective interest rate.",
		"Here is a stack trace from our payment service:\nTraceback (most recent call last):\n  File \"pay.py\"...\nWhy does this fail?",
		"Design a strategy to reduce our customer churn in Tier-2 cities. Analyze the causes and propose a plan for each region.",
		"```python\ndef settle(batch):\n    for t in batch:\n        apply(t)\n```\nRefactor this to be idempotent.",
	}
	for _, q := range cheap {
		if d := Decide(q, q, 2, 0, ""); d.Strong {
			t.Errorf("should be cheap (score %.2f %v): %q", d.Score, d.Reasons, q)
		}
	}
	for _, q := range strong {
		if d := Decide(q, q, 2, 0, ""); !d.Strong {
			t.Errorf("should be strong (score %.2f %v): %q", d.Score, d.Reasons, q)
		}
	}
	long := strings.Repeat("The customer reported an issue with the statement. ", 200)
	if d := Decide(long, "Analyze this complaint history.", 2, 0, ""); !d.Strong {
		t.Errorf("long analysis should be strong: %v", d)
	}
}

func TestOverride(t *testing.T) {
	if d := Decide("hi", "hi", 1, 0, "strong"); !d.Strong {
		t.Fatal("override strong ignored")
	}
	q := "Compare and analyze step by step"
	if d := Decide(q, q, 1, 0, "cheap"); d.Strong {
		t.Fatal("override cheap ignored")
	}
}

func TestLimiterRequestsAndTokens(t *testing.T) {
	l := NewLimiter()
	clock := time.Unix(0, 0)
	l.now = func() time.Time { return clock }
	for i := 0; i < 3; i++ {
		if ok, _ := l.Allow("k", 3, 0, 0); !ok {
			t.Fatalf("request %d should pass", i)
		}
	}
	ok, wait := l.Allow("k", 3, 0, 0)
	if ok || wait <= 0 || wait > 21*time.Second {
		t.Fatalf("4th request in the same instant should wait ~20s, got ok=%v wait=%v", ok, wait)
	}
	clock = clock.Add(20 * time.Second)
	if ok, _ := l.Allow("k", 3, 0, 0); !ok {
		t.Fatal("after 20s one request should be available")
	}
	if ok, _ := l.Allow("t", 0, 1000, 800); !ok {
		t.Fatal("800 of 1000 tokens should pass")
	}
	if ok, _ := l.Allow("t", 0, 1000, 300); ok {
		t.Fatal("only 200 tokens left")
	}
	l.Adjust("t", 1000, 800, 100) // the real request used far fewer tokens
	if ok, _ := l.Allow("t", 0, 1000, 300); !ok {
		t.Fatal("after correcting the estimate, 300 tokens should fit")
	}
	if ok, _ := l.Allow("u", 0, 1000, 5000); ok {
		t.Fatal("a request larger than the per-minute allowance must be refused")
	}
}
