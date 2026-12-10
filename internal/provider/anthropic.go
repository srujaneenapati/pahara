package provider

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"
)

// Anthropic translates OpenAI-format requests to the Anthropic Messages API
// and translates responses and stream events back.
type Anthropic struct {
	BaseURL string
	APIKey  string
	Client  *http.Client
}

const anthropicVersion = "2023-06-01"

type oaMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

type oaPart struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

// contentText flattens OpenAI content (a string or text parts) to text.
func contentText(raw json.RawMessage) (string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return "", nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s, nil
	}
	var parts []oaPart
	if err := json.Unmarshal(raw, &parts); err != nil {
		return "", fmt.Errorf("unsupported message content")
	}
	var b strings.Builder
	for _, p := range parts {
		if p.Type != "text" {
			return "", fmt.Errorf("content part type %q is not supported for Anthropic models yet", p.Type)
		}
		b.WriteString(p.Text)
	}
	return b.String(), nil
}

// translateRequest builds an Anthropic Messages request body.
func translateRequest(req *Request) (map[string]any, error) {
	var msgs []oaMessage
	if err := json.Unmarshal(req.Body["messages"], &msgs); err != nil {
		return nil, fmt.Errorf("messages: %w", err)
	}
	var system []string
	var out []map[string]any
	for _, m := range msgs {
		text, err := contentText(m.Content)
		if err != nil {
			return nil, err
		}
		switch m.Role {
		case "system", "developer":
			system = append(system, text)
		case "user", "assistant":
			// Anthropic requires alternating roles: merge consecutive same-role turns.
			if n := len(out); n > 0 && out[n-1]["role"] == m.Role {
				out[n-1]["content"] = out[n-1]["content"].(string) + "\n\n" + text
				continue
			}
			out = append(out, map[string]any{"role": m.Role, "content": text})
		default:
			return nil, fmt.Errorf("role %q (tool calling) is not supported for Anthropic models yet", m.Role)
		}
	}
	body := map[string]any{"model": req.Model, "messages": out, "max_tokens": 1024}
	if len(system) > 0 {
		body["system"] = strings.Join(system, "\n\n")
	}
	for _, k := range []string{"max_tokens", "max_completion_tokens"} {
		if v, ok := req.Body[k]; ok {
			var n int
			if json.Unmarshal(v, &n) == nil && n > 0 {
				body["max_tokens"] = n
			}
		}
	}
	for _, k := range []string{"temperature", "top_p"} {
		if v, ok := req.Body[k]; ok {
			var f float64
			if json.Unmarshal(v, &f) == nil {
				body[k] = f
			}
		}
	}
	if v, ok := req.Body["stop"]; ok {
		var one string
		var many []string
		if json.Unmarshal(v, &one) == nil && one != "" {
			body["stop_sequences"] = []string{one}
		} else if json.Unmarshal(v, &many) == nil && len(many) > 0 {
			body["stop_sequences"] = many
		}
	}
	if req.Stream {
		body["stream"] = true
	}
	return body, nil
}

var stopReasons = map[string]string{"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "tool_use": "tool_calls"}

func finishReason(r string) string {
	if v, ok := stopReasons[r]; ok {
		return v
	}
	return "stop"
}

func (p *Anthropic) post(ctx context.Context, body map[string]any) (*http.Response, error) {
	b, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, p.BaseURL+"/v1/messages", bytes.NewReader(b))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-api-key", p.APIKey)
	req.Header.Set("anthropic-version", anthropicVersion)
	resp, err := p.Client.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode/100 != 2 {
		defer resp.Body.Close()
		return nil, readError(resp)
	}
	return resp, nil
}

type anthropicResp struct {
	ID      string `json:"id"`
	Content []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	} `json:"content"`
	StopReason string `json:"stop_reason"`
	Usage      struct {
		InputTokens  int `json:"input_tokens"`
		OutputTokens int `json:"output_tokens"`
	} `json:"usage"`
}

func (p *Anthropic) Chat(ctx context.Context, req *Request) (*Response, error) {
	body, err := translateRequest(req)
	if err != nil {
		return nil, &UpstreamError{Status: http.StatusBadRequest, Body: err.Error()}
	}
	delete(body, "stream")
	resp, err := p.post(ctx, body)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	var ar anthropicResp
	if err := json.NewDecoder(resp.Body).Decode(&ar); err != nil {
		return nil, err
	}
	var text strings.Builder
	for _, c := range ar.Content {
		if c.Type == "text" {
			text.WriteString(c.Text)
		}
	}
	u := Usage{PromptTokens: ar.Usage.InputTokens, CompletionTokens: ar.Usage.OutputTokens}
	out := map[string]any{
		"id": ar.ID, "object": "chat.completion", "created": time.Now().Unix(), "model": req.Model,
		"choices": []any{map[string]any{
			"index": 0, "finish_reason": finishReason(ar.StopReason),
			"message": map[string]any{"role": "assistant", "content": text.String()},
		}},
		"usage": map[string]any{"prompt_tokens": u.PromptTokens, "completion_tokens": u.CompletionTokens,
			"total_tokens": u.PromptTokens + u.CompletionTokens},
	}
	return &Response{Body: out, Usage: u}, nil
}

func (p *Anthropic) ChatStream(ctx context.Context, req *Request, emit Emit) (Usage, error) {
	body, err := translateRequest(req)
	if err != nil {
		return Usage{}, &UpstreamError{Status: http.StatusBadRequest, Body: err.Error()}
	}
	resp, err := p.post(ctx, body)
	if err != nil {
		return Usage{}, err
	}
	defer resp.Body.Close()
	var usage Usage
	id := ""
	created := time.Now().Unix()
	chunk := func(delta map[string]any, finish any) map[string]any {
		return map[string]any{"id": id, "object": "chat.completion.chunk", "created": created, "model": req.Model,
			"choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": finish}}}
	}
	err = sseEvents(resp.Body, func(event, data string) error {
		var ev map[string]any
		if err := json.Unmarshal([]byte(data), &ev); err != nil {
			return err
		}
		if event == "" {
			event, _ = ev["type"].(string)
		}
		switch event {
		case "message_start":
			msg, _ := ev["message"].(map[string]any)
			id, _ = msg["id"].(string)
			if u, ok := msg["usage"].(map[string]any); ok {
				f, _ := u["input_tokens"].(float64)
				usage.PromptTokens = int(f)
			}
			return emit(chunk(map[string]any{"role": "assistant", "content": ""}, nil))
		case "content_block_delta":
			d, _ := ev["delta"].(map[string]any)
			if t, _ := d["type"].(string); t == "text_delta" {
				text, _ := d["text"].(string)
				return emit(chunk(map[string]any{"content": text}, nil))
			}
		case "message_delta":
			d, _ := ev["delta"].(map[string]any)
			if u, ok := ev["usage"].(map[string]any); ok {
				f, _ := u["output_tokens"].(float64)
				usage.CompletionTokens = int(f)
			}
			if r, ok := d["stop_reason"].(string); ok && r != "" {
				return emit(chunk(map[string]any{}, finishReason(r)))
			}
		case "error":
			e, _ := ev["error"].(map[string]any)
			msg, _ := e["message"].(string)
			return &UpstreamError{Status: http.StatusBadGateway, Body: msg}
		}
		return nil
	})
	if err == nil && req.ClientWantsUsage {
		err = emit(map[string]any{"id": id, "object": "chat.completion.chunk", "created": created, "model": req.Model,
			"choices": []any{}, "usage": map[string]any{"prompt_tokens": usage.PromptTokens,
				"completion_tokens": usage.CompletionTokens, "total_tokens": usage.PromptTokens + usage.CompletionTokens}})
	}
	return usage, err
}
