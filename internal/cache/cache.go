// Package cache stores model replies so repeated questions cost nothing.
//
// Privacy by construction: entries are keyed on and contain the REDACTED
// request and reply (with placeholders like [[PAN_1]]), never raw personal
// data. On a hit, the reply is restored with the CURRENT request's own
// values, so two customers asking the same question each get their own
// details back, and the cache itself holds nothing personal.
package cache

import (
	"container/list"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"sort"
	"sync"
	"time"
)

// Entry is one cached reply: an OpenAI-format chat.completion body in which
// personal data is still in placeholder form.
type Entry struct {
	Body             []byte
	PromptTokens     int
	CompletionTokens int
	CostUSD          float64 // what the original call cost: the saving on each hit
	Model            string  // the concrete model that produced it
	Created          time.Time
}

// LRU is a size-bounded, TTL-bounded least-recently-used cache.
type LRU struct {
	mu     sync.Mutex
	ll     *list.List
	items  map[string]*list.Element
	max    int
	ttl    time.Duration
	hits   int64
	misses int64
}

type item struct {
	key string
	e   *Entry
}

func NewLRU(maxEntries int, ttl time.Duration) *LRU {
	if maxEntries <= 0 {
		maxEntries = 10000
	}
	return &LRU{ll: list.New(), items: map[string]*list.Element{}, max: maxEntries, ttl: ttl}
}

func (c *LRU) Get(key string) (*Entry, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	el, ok := c.items[key]
	if !ok {
		c.misses++
		return nil, false
	}
	it := el.Value.(*item)
	if c.ttl > 0 && time.Since(it.e.Created) > c.ttl {
		c.ll.Remove(el)
		delete(c.items, key)
		c.misses++
		return nil, false
	}
	c.ll.MoveToFront(el)
	c.hits++
	return it.e, true
}

func (c *LRU) Put(key string, e *Entry) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if el, ok := c.items[key]; ok {
		el.Value.(*item).e = e
		c.ll.MoveToFront(el)
		return
	}
	c.items[key] = c.ll.PushFront(&item{key, e})
	for c.ll.Len() > c.max {
		last := c.ll.Back()
		c.ll.Remove(last)
		delete(c.items, last.Value.(*item).key)
	}
}

// Bodies returns copies of all stored reply bodies (for audits and tests).
func (c *LRU) Bodies() [][]byte {
	c.mu.Lock()
	defer c.mu.Unlock()
	var out [][]byte
	for el := c.ll.Front(); el != nil; el = el.Next() {
		out = append(out, append([]byte(nil), el.Value.(*item).e.Body...))
	}
	return out
}

func (c *LRU) Len() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.ll.Len()
}

func (c *LRU) Stats() (hits, misses int64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.hits, c.misses
}

// cacheParams are the request fields that change the answer. Anything else
// (stream, user, metadata) does not affect the reply and is left out of the key.
var cacheParams = []string{"temperature", "top_p", "max_tokens", "max_completion_tokens", "stop", "tools",
	"tool_choice", "response_format", "seed", "presence_penalty", "frequency_penalty", "n", "logit_bias"}

// Key builds the exact-match key: scope (e.g. the team), the model name the
// client asked for, the redacted messages and the answer-changing parameters.
func Key(scope, model string, redactedMessages any, body map[string]json.RawMessage) string {
	params := map[string]json.RawMessage{}
	for _, k := range cacheParams {
		if v, ok := body[k]; ok {
			params[k] = v
		}
	}
	keys := make([]string, 0, len(params))
	for k := range params {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	h := sha256.New()
	enc := json.NewEncoder(h)
	enc.Encode([]any{scope, model, redactedMessages})
	for _, k := range keys {
		h.Write([]byte(k))
		h.Write(params[k])
	}
	return hex.EncodeToString(h.Sum(nil))
}
