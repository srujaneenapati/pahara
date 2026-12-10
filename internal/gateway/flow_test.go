package gateway

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/srujaneenapati/pahara/internal/config"
)

// fakeAgent answers every request with a send_email tool call: "to" is the
// last email placeholder the model saw, "body" is the whole user message.
func fakeAgent(t *testing.T) *upstream {
	u := &upstream{}
	emailRe := regexp.MustCompile(`\[\[EMAIL_\d+\]\]`)
	u.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b := u.record(r)
		text := lastUserText(b)
		to := ""
		if m := emailRe.FindAllString(text, -1); len(m) > 0 {
			to = m[len(m)-1]
		}
		args, _ := json.Marshal(map[string]any{"to": to, "body": text})
		if b["stream"] == true {
			w.Header().Set("Content-Type", "text/event-stream")
			first, _ := json.Marshal(map[string]any{"id": "a", "choices": []any{map[string]any{"index": 0, "delta": map[string]any{
				"role": "assistant", "tool_calls": []any{map[string]any{"index": 0, "id": "call_1", "type": "function",
					"function": map[string]any{"name": "send_email", "arguments": ""}}}}, "finish_reason": nil}}})
			fmt.Fprintf(w, "data: %s\n\n", first)
			a := string(args)
			for i := 0; i < len(a); i += 5 { // arguments split mid-placeholder
				c, _ := json.Marshal(map[string]any{"id": "a", "choices": []any{map[string]any{"index": 0, "delta": map[string]any{
					"tool_calls": []any{map[string]any{"index": 0, "function": map[string]any{"arguments": a[i:min(len(a), i+5)]}}}},
					"finish_reason": nil}}})
				fmt.Fprintf(w, "data: %s\n\n", c)
			}
			fmt.Fprint(w, `data: {"id":"a","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`+"\n\n")
			fmt.Fprint(w, "data: [DONE]\n\n")
			return
		}
		json.NewEncoder(w).Encode(map[string]any{"id": "a", "object": "chat.completion",
			"choices": []any{map[string]any{"index": 0, "finish_reason": "tool_calls", "message": map[string]any{
				"role": "assistant", "content": nil, "tool_calls": []any{map[string]any{"id": "call_1", "type": "function",
					"function": map[string]any{"name": "send_email", "arguments": string(args)}}}}}},
			"usage": map[string]any{"prompt_tokens": 50, "completion_tokens": 10}})
	}))
	t.Cleanup(u.srv.Close)
	return u
}

func flowEnv(t *testing.T, action string, cache bool) *env {
	agent := fakeAgent(t)
	return newEnv(t, func(c *config.Config) {
		c.Providers["agent"] = config.ProviderConfig{Type: "openai", BaseURL: agent.srv.URL, APIKey: "x"}
		c.Models = append(c.Models, config.ModelConfig{Name: "agent", Provider: "agent"})
		p := c.Policies["default"]
		r := config.ToolRuleConfig{Tools: []string{"*_email"}, Deny: []string{"AADHAAR", "PAN"}, Action: action}
		r.UnlessArg.Name, r.UnlessArg.Matches = "to", `@sahyadribank\.com$`
		p.ToolRules = []config.ToolRuleConfig{r}
		c.Policies["default"] = p
		if cache {
			c.Cache = config.CacheConfig{Enabled: true}
		}
	})
}

// toolArgs returns the send_email arguments from a JSON reply or an SSE stream.
func toolArgs(t *testing.T, body string, stream bool) map[string]any {
	var raw string
	if !stream {
		var out struct {
			Choices []struct {
				Message struct {
					ToolCalls []struct {
						Function struct{ Arguments string }
					} `json:"tool_calls"`
				}
			}
		}
		json.Unmarshal([]byte(body), &out)
		if len(out.Choices) == 0 || len(out.Choices[0].Message.ToolCalls) == 0 {
			t.Fatalf("no tool call in %s", body)
		}
		raw = out.Choices[0].Message.ToolCalls[0].Function.Arguments
	} else {
		for _, line := range strings.Split(body, "\n") {
			if !strings.HasPrefix(line, "data: {") {
				continue
			}
			var c struct {
				Choices []struct {
					Delta struct {
						ToolCalls []struct {
							Function struct{ Arguments string }
						} `json:"tool_calls"`
					}
				}
			}
			json.Unmarshal([]byte(line[6:]), &c)
			for _, ch := range c.Choices {
				for _, tc := range ch.Delta.ToolCalls {
					raw += tc.Function.Arguments
				}
			}
		}
	}
	var args map[string]any
	if err := json.Unmarshal([]byte(raw), &args); err != nil {
		t.Fatalf("arguments are not valid JSON: %q (%v)", raw, err)
	}
	return args
}

func TestFlowWithholdsOutsideRecipient(t *testing.T) {
	for _, stream := range []bool{false, true} {
		e := flowEnv(t, "withhold", false)
		r, body := e.post("pk-support", chatBody("agent", "Email Aadhaar 9429 4397 3591 and phone 9876543210 to ravi.k@gmail.com", stream))
		args := toolArgs(t, body, stream)
		b, _ := args["body"].(string)
		if args["to"] != "ravi.k@gmail.com" || strings.Contains(b, "9429") || !strings.Contains(b, "[[AADHAAR_1]]") ||
			!strings.Contains(b, "9876543210") {
			t.Fatalf("stream=%v: Aadhaar must stay a placeholder, phone and recipient restored: %+v", stream, args)
		}
		if !stream && !strings.Contains(r.Header.Get("X-Pahara-Flow"), "withhold AADHAAR in send_email") {
			t.Fatalf("flow header: %q", r.Header.Get("X-Pahara-Flow"))
		}
		// the audit log records the decision, without values
		var audit []byte
		for i := 0; i < 100 && !strings.Contains(string(audit), `"flows"`); i++ {
			time.Sleep(10 * time.Millisecond) // the audit record is written just after the response
			audit, _ = os.ReadFile(e.auditPath)
		}
		if !strings.Contains(string(audit), `"flows":[{"tool":"send_email","types":["AADHAAR"],"action":"withhold"`) ||
			strings.Contains(string(audit), "9429") {
			t.Fatalf("stream=%v: audit should record the flow without the value:\n%s", stream, audit)
		}
	}
}

func TestFlowAllowsInternalRecipient(t *testing.T) {
	for _, stream := range []bool{false, true} {
		e := flowEnv(t, "withhold", false)
		_, body := e.post("pk-support", chatBody("agent", "Email Aadhaar 9429 4397 3591 to asha@sahyadribank.com", stream))
		args := toolArgs(t, body, stream)
		if b, _ := args["body"].(string); !strings.Contains(b, "9429 4397 3591") || args["to"] != "asha@sahyadribank.com" {
			t.Fatalf("stream=%v: an internal recipient may receive it: %+v", stream, args)
		}
	}
}

func TestFlowBlock(t *testing.T) {
	e := flowEnv(t, "block", false)
	r, body := e.post("pk-support", chatBody("agent", "Send PAN ABCPE1234F to x@gmail.com", false))
	if r.StatusCode != 403 || !strings.Contains(body, "data_flow_violation") || strings.Contains(body, "ABCPE1234F") {
		t.Fatalf("block: %d %s", r.StatusCode, body)
	}
	_, body = e.post("pk-support", chatBody("agent", "Send PAN ABCPE1234F to x@gmail.com", true))
	if !strings.Contains(body, "data_flow_violation") || strings.Contains(body, "ABCPE1234F") {
		t.Fatalf("stream block: %s", body)
	}
}

// A cached reply must go through the same rules: one cache entry, two
// customers, one recipient inside the bank and one outside.
func TestFlowAppliesToCachedReplies(t *testing.T) {
	e := flowEnv(t, "withhold", true)
	_, b1 := e.post("pk-support", det("agent", "Email Aadhaar 9429 4397 3591 to asha@sahyadribank.com", false))
	r2, b2 := e.post("pk-support", det("agent", "Email Aadhaar 2812 6651 7236 to ravi.k@gmail.com", false))
	if r2.Header.Get("X-Pahara-Cache") != "exact" {
		t.Fatalf("second request should be a cache hit")
	}
	a1, a2 := toolArgs(t, b1, false), toolArgs(t, b2, false)
	if s, _ := a1["body"].(string); !strings.Contains(s, "9429 4397 3591") {
		t.Fatalf("internal: %+v", a1)
	}
	if s, _ := a2["body"].(string); strings.Contains(s, "2812") || a2["to"] != "ravi.k@gmail.com" {
		t.Fatalf("cached reply to an outside recipient must withhold: %+v", a2)
	}
}

func TestFlowConfigErrors(t *testing.T) {
	bad := []config.ToolRuleConfig{{Tools: []string{"x"}, Deny: []string{"NOT_A_TYPE"}}, {Tools: nil, Deny: []string{"PAN"}},
		{Tools: []string{"x"}, Deny: []string{"PAN"}, Action: "explode"}}
	for i, r := range bad {
		p := config.PolicyConfig{ToolRules: []config.ToolRuleConfig{r}}
		if _, err := p.Flow(); err == nil {
			t.Errorf("rule %d should be rejected", i)
		}
	}
}
