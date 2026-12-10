// Package provider talks to upstream model APIs. Every provider accepts an
// OpenAI-format chat request and returns OpenAI-format responses and stream
// chunks, so the gateway (and its clients) only ever see one format.
package provider

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/srujaneenapati/pahara/internal/config"
)

// Request is an OpenAI-format chat completion request. Body holds every
// field the client sent (tools, temperature, ...) so nothing is lost.
type Request struct {
	Body             map[string]json.RawMessage
	Model            string // upstream model id
	Stream           bool
	ClientWantsUsage bool // the client asked for stream_options.include_usage
}

type Usage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
}

// Response is an OpenAI-format chat.completion object.
type Response struct {
	Body  map[string]any
	Usage Usage
}

// Emit receives OpenAI-format chat.completion.chunk objects.
type Emit func(chunk map[string]any) error

type Provider interface {
	Chat(ctx context.Context, req *Request) (*Response, error)
	ChatStream(ctx context.Context, req *Request, emit Emit) (Usage, error)
}

// UpstreamError carries the provider's HTTP status back to the client.
type UpstreamError struct {
	Status int
	Body   string
}

func (e *UpstreamError) Error() string {
	return fmt.Sprintf("upstream returned %d: %s", e.Status, truncate(e.Body, 300))
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}

func New(cfg config.ProviderConfig) (Provider, error) {
	timeout := time.Duration(cfg.TimeoutS) * time.Second
	if timeout == 0 {
		timeout = 120 * time.Second
	}
	client := &http.Client{Timeout: timeout}
	switch cfg.Type {
	case "openai":
		base := cfg.BaseURL
		if base == "" {
			base = "https://api.openai.com/v1"
		}
		return &OpenAI{BaseURL: strings.TrimRight(base, "/"), APIKey: cfg.Key(), Client: client}, nil
	case "anthropic":
		base := cfg.BaseURL
		if base == "" {
			base = "https://api.anthropic.com"
		}
		return &Anthropic{BaseURL: strings.TrimRight(base, "/"), APIKey: cfg.Key(), Client: client}, nil
	case "mock":
		return &Mock{}, nil
	}
	return nil, fmt.Errorf("unknown provider type %q", cfg.Type)
}

// sseEvents reads a text/event-stream and calls fn(event, data) per event.
func sseEvents(r io.Reader, fn func(event, data string) error) error {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 64*1024), 16*1024*1024)
	var event string
	var data strings.Builder
	flush := func() error {
		if data.Len() == 0 {
			event = ""
			return nil
		}
		d := strings.TrimSuffix(data.String(), "\n")
		data.Reset()
		e := event
		event = ""
		return fn(e, d)
	}
	for sc.Scan() {
		line := sc.Text()
		switch {
		case line == "":
			if err := flush(); err != nil {
				return err
			}
		case strings.HasPrefix(line, "event:"):
			event = strings.TrimSpace(line[6:])
		case strings.HasPrefix(line, "data:"):
			data.WriteString(strings.TrimPrefix(line[5:], " "))
			data.WriteByte('\n')
		}
	}
	if err := sc.Err(); err != nil {
		return err
	}
	return flush()
}

func readError(resp *http.Response) error {
	b, _ := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
	return &UpstreamError{Status: resp.StatusCode, Body: string(b)}
}
