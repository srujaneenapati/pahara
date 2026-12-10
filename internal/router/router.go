// Package router decides whether a request needs a strong (expensive) model
// or a cheap one, and limits request rates per API key.
//
// The complexity score is a transparent heuristic (v1): long inputs, code,
// multi-step reasoning words and long conversations push towards the strong
// model. Teams can override per request with the header
// "X-Pahara-Route: strong|cheap".
package router

import (
	"regexp"
	"strings"
)

type Decision struct {
	Score   float64  `json:"score"`
	Strong  bool     `json:"strong"`
	Reasons []string `json:"reasons,omitempty"`
}

var (
	codeRe      = regexp.MustCompile("```|\\bdef \\w+\\(|\\bfunc \\w+\\(|\\bclass \\w+|\\bSELECT\\b.+\\bFROM\\b|\\bimport \\w+|=>|\\{\\s*\\n|;\\s*\\n|\\bstack trace\\b|Traceback \\(most recent")
	reasoningRe = regexp.MustCompile(`(?i)\b(step by step|analy[sz]e|analysis|compare|trade-?offs?|prove|derive|design|architect|strategy|plan for|evaluate|reason|why does|explain why|pros and cons|optimi[sz]e|debug|refactor|calculate|forecast|legal|contract|diagnos)`)
	simpleRe    = regexp.MustCompile(`(?i)^\s*(hi|hello|thanks|thank you|ok|yes|no|what is|what's|when|where|who|translate|summari[sz]e in one|fix the grammar|rephrase)\b`)
)

// Score rates how much a conversation needs a strong model, in [0, 1].
// userText is the concatenated user/tool content; turns is the message count.
func Score(userText, lastUser string, turns int) Decision {
	d := Decision{}
	add := func(v float64, why string) {
		d.Score += v
		d.Reasons = append(d.Reasons, why)
	}
	n := len(userText)
	switch {
	case n > 8000:
		add(0.5, "very long input")
	case n > 2500:
		add(0.3, "long input")
	case n > 800:
		add(0.1, "medium input")
	}
	if codeRe.MatchString(userText) {
		add(0.4, "code")
	}
	if m := reasoningRe.FindAllString(lastUser, -1); len(m) > 0 {
		add(0.25+0.1*float64(min(len(m)-1, 2)), "reasoning: "+strings.ToLower(m[0]))
	}
	if strings.Count(lastUser, "?") >= 3 {
		add(0.1, "several questions")
	}
	if turns > 8 {
		add(0.1, "long conversation")
	}
	if simpleRe.MatchString(lastUser) && n < 400 {
		add(-0.2, "simple request")
	}
	if d.Score < 0 {
		d.Score = 0
	}
	if d.Score > 1 {
		d.Score = 1
	}
	return d
}

// Decide applies the threshold and an optional per-request override.
func Decide(userText, lastUser string, turns int, threshold float64, override string) Decision {
	d := Score(userText, lastUser, turns)
	if threshold == 0 {
		threshold = 0.35
	}
	d.Strong = d.Score >= threshold
	switch strings.ToLower(override) {
	case "strong":
		d.Strong, d.Reasons = true, append(d.Reasons, "override")
	case "cheap":
		d.Strong, d.Reasons = false, append(d.Reasons, "override")
	}
	return d
}
