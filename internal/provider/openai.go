package provider

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
)

// OpenAI speaks the OpenAI Chat Completions API. It also works for any
// OpenAI-compatible server: Ollama, vLLM, LM Studio, Together, Groq, etc.
type OpenAI struct {
	BaseURL string
	APIKey  string
	Client  *http.Client
}

func (p *OpenAI) post(ctx context.Context, body map[string]json.RawMessage) (*http.Response, error) {
	b, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, p.BaseURL+"/chat/completions", bytes.NewReader(b))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if p.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+p.APIKey)
	}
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

func withModel(body map[string]json.RawMessage, model string) map[string]json.RawMessage {
	out := make(map[string]json.RawMessage, len(body)+1)
	for k, v := range body {
		out[k] = v
	}
	m, _ := json.Marshal(model)
	out["model"] = m
	return out
}

func (p *OpenAI) Chat(ctx context.Context, req *Request) (*Response, error) {
	body := withModel(req.Body, req.Model)
	delete(body, "stream")
	delete(body, "stream_options")
	resp, err := p.post(ctx, body)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	var out map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, err
	}
	return &Response{Body: out, Usage: usageFrom(out["usage"])}, nil
}

func (p *OpenAI) ChatStream(ctx context.Context, req *Request, emit Emit) (Usage, error) {
	body := withModel(req.Body, req.Model)
	body["stream"] = json.RawMessage("true")
	// Always ask for usage so budgets work; drop the usage chunk later if the
	// client didn't ask for it.
	body["stream_options"] = json.RawMessage(`{"include_usage":true}`)
	resp, err := p.post(ctx, body)
	if err != nil {
		return Usage{}, err
	}
	defer resp.Body.Close()
	var usage Usage
	err = sseEvents(resp.Body, func(_, data string) error {
		if data == "[DONE]" {
			return nil
		}
		var chunk map[string]any
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			return err
		}
		if u, ok := chunk["usage"]; ok && u != nil {
			usage = usageFrom(u)
			if choices, _ := chunk["choices"].([]any); len(choices) == 0 && !req.ClientWantsUsage {
				return nil
			}
		}
		return emit(chunk)
	})
	return usage, err
}

func usageFrom(v any) Usage {
	m, _ := v.(map[string]any)
	num := func(k string) int {
		f, _ := m[k].(float64)
		return int(f)
	}
	return Usage{PromptTokens: num("prompt_tokens"), CompletionTokens: num("completion_tokens")}
}
