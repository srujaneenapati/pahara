package cache

import (
	"encoding/json"
	"fmt"
	"testing"
	"time"
)

func TestLRUEvictionAndTTL(t *testing.T) {
	c := NewLRU(2, 50*time.Millisecond)
	c.Put("a", &Entry{Created: time.Now()})
	c.Put("b", &Entry{Created: time.Now()})
	c.Get("a") // a is now most recent
	c.Put("c", &Entry{Created: time.Now()})
	if _, ok := c.Get("b"); ok {
		t.Fatal("b should have been evicted (least recently used)")
	}
	if _, ok := c.Get("a"); !ok {
		t.Fatal("a should still be cached")
	}
	time.Sleep(60 * time.Millisecond)
	if _, ok := c.Get("a"); ok {
		t.Fatal("a should have expired")
	}
}

func TestKeyIgnoresStreamButNotTemperatureOrScope(t *testing.T) {
	msgs := []map[string]any{{"role": "user", "content": "PAN [[PAN_1]] refund?"}}
	b1 := map[string]json.RawMessage{"temperature": json.RawMessage("0"), "stream": json.RawMessage("true")}
	b2 := map[string]json.RawMessage{"temperature": json.RawMessage("0"), "stream": json.RawMessage("false")}
	b3 := map[string]json.RawMessage{"temperature": json.RawMessage("0.7")}
	if Key("t", "m", msgs, b1) != Key("t", "m", msgs, b2) {
		t.Fatal("stream flag must not change the key")
	}
	if Key("t", "m", msgs, b1) == Key("t", "m", msgs, b3) {
		t.Fatal("temperature must change the key")
	}
	if Key("team-a", "m", msgs, b1) == Key("team-b", "m", msgs, b1) {
		t.Fatal("scope must change the key")
	}
}

func TestGuard(t *testing.T) {
	cases := map[string]string{
		"Refund for order 12,345 please":           "12345#refund",
		"refund for order 12345?":                  "12345#refund",
		"What is the status of [[PAN_1]] and 7.5%": "75|[[PAN_1]]#",
		"How do I reset my password?":              "#password",
		"Is the branch open on Saturday?":          "#saturday;open",
	}
	for q, want := range cases {
		if got := Guard(q); got != want {
			t.Errorf("Guard(%q) = %q, want %q", q, got, want)
		}
	}
}

func TestSemanticRequiresGuardContextAndThreshold(t *testing.T) {
	s := NewSemantic(10, time.Hour, 0.9)
	v := Normalize([]float32{1, 0, 0})
	near := Normalize([]float32{0.98, 0.2, 0})
	far := Normalize([]float32{0.5, 0.86, 0})
	s.Add(v, "team", "m", "ctx", "123", &Entry{Body: []byte("x"), Created: time.Now()})
	if _, sim, ok := s.Lookup(near, "team", "m", "ctx", "123"); !ok {
		t.Fatalf("near vector should hit (sim %.3f)", sim)
	}
	for name, args := range map[string][5]any{
		"far":           {far, "team", "m", "ctx", "123"},
		"other order":   {near, "team", "m", "ctx", "124"},
		"other team":    {near, "other", "m", "ctx", "123"},
		"other model":   {near, "team", "m2", "ctx", "123"},
		"other context": {near, "team", "m", "ctx2", "123"},
	} {
		if _, _, ok := s.Lookup(args[0].([]float32), args[1].(string), args[2].(string), args[3].(string), args[4].(string)); ok {
			t.Errorf("%s: should not hit", name)
		}
	}
}

func TestSemanticEvictsOldest(t *testing.T) {
	s := NewSemantic(3, 0, 0.99)
	for i := 0; i < 5; i++ {
		s.Add(Normalize([]float32{float32(i + 1), 1}), "t", "m", "", fmt.Sprint(i), &Entry{Created: time.Now()})
	}
	if s.Len() != 3 {
		t.Fatalf("len %d", s.Len())
	}
	if _, _, ok := s.Lookup(Normalize([]float32{1, 1}), "t", "m", "", "0"); ok {
		t.Fatal("oldest entry should be gone")
	}
}

func TestKeywordsSeparateNearMisses(t *testing.T) {
	pairs := [][2]string{
		{"Is the branch open on Saturday?", "Is the branch open on Sunday?"},
		{"How do I activate international usage?", "How do I deactivate international usage?"},
		{"How do I block my credit card?", "How do I block my debit card?"},
		{"How long does NEFT take?", "How long does RTGS take?"},
	}
	for _, p := range pairs {
		if Guard(p[0]) == Guard(p[1]) {
			t.Errorf("guard should separate %q and %q", p[0], p[1])
		}
	}
	if Guard("How do I block my debit card?") != Guard("My debit card is lost, how can I block it?") {
		t.Error("a paraphrase with the same keywords should pass the guard")
	}
}
