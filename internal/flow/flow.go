// Package flow controls where personal data may go when an AI agent calls
// tools. Because the model only ever sees placeholders, the gateway knows
// exactly which kinds of personal data are inside a tool call's arguments
// before restoring them, so a policy can say:
//
//	Aadhaar, PAN and patient IDs may not go into send_email,
//	unless every recipient is inside sahyadribank.com.
//
// "withhold" restores everything except the denied types (the tool gets
// "[[AADHAAR_1]]"); "block" refuses the whole reply.
package flow

import (
	"encoding/json"
	"fmt"
	"path"
	"regexp"
	"strings"

	"github.com/srujaneenapati/pahara/internal/pii"
)

type Action string

const (
	Withhold Action = "withhold"
	Block    Action = "block"
)

type Rule struct {
	Tools []string   // glob patterns: "send_email", "*_email", "*"
	Deny  []pii.Type // "*" in config means every personal-data type
	All   bool
	// Unless: the rule does not apply when every value of argument UnlessArg
	// (in the restored arguments) matches UnlessRe, e.g. internal recipients.
	UnlessArg string
	UnlessRe  *regexp.Regexp
	Action    Action
}

// Decision is one rule firing on one tool call; it goes into the audit log.
type Decision struct {
	Tool   string     `json:"tool"`
	Types  []pii.Type `json:"types"`
	Action Action     `json:"action"`
	Reason string     `json:"reason,omitempty"`
}

type Policy struct{ Rules []Rule }

func (p Policy) Empty() bool { return len(p.Rules) == 0 }

// Apply decides what a tool call may receive. redactedArgs is the arguments
// JSON as the model wrote it (placeholders). It returns the arguments to send
// on and the decisions; blocked is true if a block rule fired.
func (p Policy) Apply(tool, redactedArgs string, v *pii.Vault) (args string, decisions []Decision, blocked bool) {
	present := v.TypesIn(redactedArgs)
	if len(present) == 0 || p.Empty() {
		return v.Restore(redactedArgs), nil, false
	}
	full := v.Restore(redactedArgs)
	deny := map[pii.Type]bool{}
	for _, r := range p.Rules {
		if !matchTool(r.Tools, tool) {
			continue
		}
		var hit []pii.Type
		for _, t := range present {
			if r.All || contains(r.Deny, t) {
				hit = append(hit, t)
			}
		}
		if len(hit) == 0 {
			continue
		}
		if r.UnlessArg != "" && r.UnlessRe != nil && allMatch(full, r.UnlessArg, r.UnlessRe) {
			continue
		}
		reason := "denied for this tool"
		if r.UnlessArg != "" {
			reason = fmt.Sprintf("%s is outside the allowed destinations", r.UnlessArg)
		}
		decisions = append(decisions, Decision{Tool: tool, Types: hit, Action: r.Action, Reason: reason})
		if r.Action == Block {
			blocked = true
		}
		for _, t := range hit {
			deny[t] = true
		}
	}
	if len(deny) == 0 {
		return full, nil, false
	}
	return v.RestoreExcept(redactedArgs, deny), decisions, blocked
}

func matchTool(patterns []string, tool string) bool {
	for _, p := range patterns {
		if ok, _ := path.Match(p, tool); ok || p == "*" {
			return true
		}
	}
	return false
}

func contains(ts []pii.Type, t pii.Type) bool {
	for _, x := range ts {
		if x == t {
			return true
		}
	}
	return false
}

// allMatch: every string value of the argument (a dotted path; arrays
// allowed) matches re. A missing argument does not match, so the rule applies.
func allMatch(argsJSON, name string, re *regexp.Regexp) bool {
	var v any
	if json.Unmarshal([]byte(argsJSON), &v) != nil {
		return false
	}
	for _, part := range strings.Split(name, ".") {
		m, ok := v.(map[string]any)
		if !ok {
			return false
		}
		if v, ok = m[part]; !ok {
			return false
		}
	}
	var vals []string
	var collect func(any)
	collect = func(x any) {
		switch y := x.(type) {
		case string:
			// "a@x.com, b@y.com" is two recipients
			for _, s := range strings.Split(y, ",") {
				if s = strings.TrimSpace(s); s != "" {
					vals = append(vals, s)
				}
			}
		case []any:
			for _, z := range y {
				collect(z)
			}
		}
	}
	collect(v)
	if len(vals) == 0 {
		return false
	}
	for _, s := range vals {
		if !re.MatchString(s) {
			return false
		}
	}
	return true
}
