package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"
)

// Embedder turns a (redacted) question into a vector for the semantic cache.
type Embedder interface {
	Embed(ctx context.Context, text string) ([]float32, error)
}

// HTTPEmbedder calls the ML sidecar's POST /embed {"texts": [...]}.
type HTTPEmbedder struct {
	URL    string
	Client *http.Client
}

func NewHTTPEmbedder(url string, timeout time.Duration) *HTTPEmbedder {
	if timeout == 0 {
		timeout = 300 * time.Millisecond
	}
	return &HTTPEmbedder{URL: strings.TrimRight(url, "/") + "/embed", Client: &http.Client{Timeout: timeout}}
}

func (e *HTTPEmbedder) Embed(ctx context.Context, text string) ([]float32, error) {
	b, _ := json.Marshal(map[string]any{"texts": []string{text}})
	req, err := http.NewRequestWithContext(ctx, "POST", e.URL, bytes.NewReader(b))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := e.Client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("embed: status %d", resp.StatusCode)
	}
	var out struct {
		Vectors [][]float32 `json:"vectors"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, err
	}
	if len(out.Vectors) != 1 || len(out.Vectors[0]) == 0 {
		return nil, fmt.Errorf("embed: bad response")
	}
	return out.Vectors[0], nil
}

// LearnedRouter returns P(the cheap model's answer will not be good enough).
type LearnedRouter interface {
	Predict(ctx context.Context, text string) (float64, error)
}

// HTTPRouter calls the ML sidecar's POST /route {"text": "..."}.
type HTTPRouter struct {
	URL    string
	Client *http.Client
}

func NewHTTPRouter(url string, timeout time.Duration) *HTTPRouter {
	if timeout == 0 {
		timeout = 300 * time.Millisecond
	}
	return &HTTPRouter{URL: strings.TrimRight(url, "/") + "/route", Client: &http.Client{Timeout: timeout}}
}

func (r *HTTPRouter) Predict(ctx context.Context, text string) (float64, error) {
	if len(text) > 2000 {
		text = text[:2000]
	}
	b, _ := json.Marshal(map[string]string{"text": text})
	req, err := http.NewRequestWithContext(ctx, "POST", r.URL, bytes.NewReader(b))
	if err != nil {
		return 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := r.Client.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return 0, fmt.Errorf("route: status %d", resp.StatusCode)
	}
	var out struct {
		P *float64 `json:"p_cheap_fails"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || out.P == nil {
		return 0, fmt.Errorf("route: bad response")
	}
	return *out.P, nil
}
