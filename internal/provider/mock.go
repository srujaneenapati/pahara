package provider

import (
	"context"
	"encoding/json"
	"regexp"
	"strings"
	"time"
)

// Mock echoes the last user message back. It needs no API key, so the whole
// gateway (redaction, restore, budgets, audit) can be demoed and tested
// offline: the reply shows exactly what the model received.
type Mock struct {
	Delay time.Duration
}

func (m *Mock) reply(req *Request) (string, int) {
	var msgs []oaMessage
	_ = json.Unmarshal(req.Body["messages"], &msgs)
	prompt := 0
	last := ""
	for _, msg := range msgs {
		t, _ := contentText(msg.Content)
		prompt += len(t)/4 + 4
		if msg.Role == "user" {
			last = t
		}
	}
	return "The model received: " + last, prompt
}

// offersTool reports whether the request lets the model call this tool.
func offersTool(req *Request, name string) bool {
	var tools []struct {
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	_ = json.Unmarshal(req.Body["tools"], &tools)
	for _, t := range tools {
		if t.Function.Name == name {
			return true
		}
	}
	return false
}

var mockEmailRe = regexp.MustCompile(`\[\[EMAIL_\d+\]\]|[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}`)

func (m *Mock) Chat(ctx context.Context, req *Request) (*Response, error) {
	if m.Delay > 0 {
		time.Sleep(m.Delay)
	}
	text, prompt := m.reply(req)
	if offersTool(req, "send_email") {
		// agent demo: "decide" to email the user's message to the last address in it
		msg := strings.TrimPrefix(text, "The model received: ")
		to := ""
		if all := mockEmailRe.FindAllString(msg, -1); len(all) > 0 {
			to = all[len(all)-1]
		}
		args, _ := json.Marshal(map[string]string{"to": to, "body": msg})
		u := Usage{PromptTokens: prompt, CompletionTokens: len(args)/4 + 1}
		return &Response{Usage: u, Body: map[string]any{
			"id": "mock-1", "object": "chat.completion", "created": time.Now().Unix(), "model": req.Model,
			"choices": []any{map[string]any{"index": 0, "finish_reason": "tool_calls", "message": map[string]any{
				"role": "assistant", "content": nil, "tool_calls": []any{map[string]any{"id": "call_1", "type": "function",
					"function": map[string]any{"name": "send_email", "arguments": string(args)}}}}}},
			"usage": map[string]any{"prompt_tokens": u.PromptTokens, "completion_tokens": u.CompletionTokens,
				"total_tokens": u.PromptTokens + u.CompletionTokens},
		}}, nil
	}
	u := Usage{PromptTokens: prompt, CompletionTokens: len(text)/4 + 1}
	return &Response{Usage: u, Body: map[string]any{
		"id": "mock-1", "object": "chat.completion", "created": time.Now().Unix(), "model": req.Model,
		"choices": []any{map[string]any{"index": 0, "finish_reason": "stop",
			"message": map[string]any{"role": "assistant", "content": text}}},
		"usage": map[string]any{"prompt_tokens": u.PromptTokens, "completion_tokens": u.CompletionTokens,
			"total_tokens": u.PromptTokens + u.CompletionTokens},
	}}, nil
}

func (m *Mock) ChatStream(ctx context.Context, req *Request, emit Emit) (Usage, error) {
	text, prompt := m.reply(req)
	mk := func(delta map[string]any, finish any) map[string]any {
		return map[string]any{"id": "mock-1", "object": "chat.completion.chunk", "created": time.Now().Unix(),
			"model": req.Model, "choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": finish}}}
	}
	if err := emit(mk(map[string]any{"role": "assistant", "content": ""}, nil)); err != nil {
		return Usage{}, err
	}
	// Stream in 5-byte pieces so placeholders get split across chunks.
	for i := 0; i < len(text); i += 5 {
		if m.Delay > 0 {
			time.Sleep(m.Delay / 20)
		}
		end := min(len(text), i+5)
		if err := ctx.Err(); err != nil {
			return Usage{}, err
		}
		if err := emit(mk(map[string]any{"content": text[i:end]}, nil)); err != nil {
			return Usage{}, err
		}
	}
	u := Usage{PromptTokens: prompt, CompletionTokens: len(strings.Fields(text))}
	if err := emit(mk(map[string]any{}, "stop")); err != nil {
		return u, err
	}
	return u, nil
}
