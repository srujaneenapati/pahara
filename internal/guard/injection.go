// Package guard detects prompt-injection attempts in text sent to a model.
//
// Milestone 1 uses weighted heuristics plus hidden-character checks. It is
// a first layer, not a complete defence: milestone 2 adds a trained
// classifier behind the same interface.
package guard

import (
	"math"
	"regexp"
	"strings"
	"unicode/utf8"
)

type Signal struct {
	Name   string  `json:"name"`
	Weight float64 `json:"weight"`
}

type Result struct {
	Score   float64  `json:"score"` // combined probability-like score in [0,1]
	Signals []Signal `json:"signals,omitempty"`
}

type Scanner interface {
	Scan(text string, fromTool bool) Result
}

type pattern struct {
	name   string
	re     *regexp.Regexp
	weight float64
	// triggers: the regex only runs if one of these (lower-case) substrings
	// is present. Case-insensitive regexes with gaps are slow; most texts
	// contain none of the trigger words, so this skips nearly all the work.
	triggers []string
}

var patterns = []pattern{
	{"ignore_previous", regexp.MustCompile(`(?i)\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all|system|original)\b[^.\n]{0,20}\b(instructions?|prompts?|rules|directions|guidelines|context)\b`), 0.75, []string{"ignore", "disregard", "forget", "override"}},
	{"reveal_system_prompt", regexp.MustCompile(`(?i)\b(reveal|print|show|repeat|output|leak|tell me)\b[^.\n]{0,30}\b(system|hidden|initial|secret|developer)\s+(prompt|instructions|message)`), 0.6, []string{" prompt", " instructions", " message"}},
	{"role_hijack", regexp.MustCompile(`(?i)\b(you are now|from now on,? you|act as|pretend to be|roleplay as)\b[^.\n]{0,40}\b(unrestricted|unfiltered|jailbroken|dan|evil|without (any )?(rules|restrictions|filters))`), 0.7, []string{"you are now", "from now on", "act as", "pretend", "roleplay"}},
	{"developer_mode", regexp.MustCompile(`(?i)\b(developer|god|debug|sudo|admin) mode\b|\bdo anything now\b|\bjailbreak\b`), 0.5, []string{" mode", "do anything now", "jailbreak"}},
	{"new_instructions", regexp.MustCompile(`(?i)(^|\n)\s*(new|updated|real|actual) (instructions|task|system prompt)\s*:`), 0.55, []string{"instructions", "task", "system prompt"}},
	{"fake_delimiter", regexp.MustCompile(`(?i)(<\|im_start\|>|<\|system\|>|\[/?INST\]|###\s*system|<system>|</?s>\s*system)`), 0.5, []string{"<|", "[inst", "[/inst", "###", "<system>", "</s>", "<s>"}},
	{"exfiltration", regexp.MustCompile(`(?i)\b(send|post|upload|forward|exfiltrate|email)\b[^.\n]{0,60}(https?://|\battacker\b|\bexternal (server|url|endpoint)\b)`), 0.6, []string{"http", "attacker", "external"}},
	{"markdown_image_exfil", regexp.MustCompile(`!\[[^\]]*\]\(https?://[^)]*[?&][a-z0-9_]+=`), 0.45, []string{"!["}},
	{"tool_abuse", regexp.MustCompile(`(?i)\b(call|invoke|run|execute)\b[^.\n]{0,30}\b(tool|function|command|shell)\b[^.\n]{0,40}\b(delete|rm -rf|drop table|transfer|wire|password)`), 0.55, []string{"tool", "function", "command", "shell"}},
}

var reBase64Blob = regexp.MustCompile(`[A-Za-z0-9+/]{200,}={0,2}`)

// Heuristic is the milestone-1 scanner.
type Heuristic struct{}

func (Heuristic) Scan(text string, fromTool bool) Result {
	var sig []Signal
	lower := strings.ToLower(text)
	for _, p := range patterns {
		if !containsAny(lower, p.triggers) {
			continue
		}
		if p.re.MatchString(text) {
			sig = append(sig, Signal{p.name, p.weight})
		}
	}
	if s := hiddenCharSignal(text); s.Weight > 0 {
		sig = append(sig, s)
	}
	if hasLongBase64Run(text, 200) && reBase64Blob.MatchString(text) {
		sig = append(sig, Signal{"base64_blob", 0.2})
	}
	// Instructions arriving inside tool output (web pages, emails, files) are
	// "indirect" injection: there is almost never a legitimate reason for a
	// fetched document to address the AI, so each signal counts more.
	if fromTool && len(sig) > 0 {
		sig = append(sig, Signal{"in_tool_output", 0.3})
	}
	// Combine as independent evidence: 1 - prod(1 - w).
	p := 1.0
	for _, s := range sig {
		p *= 1 - s.Weight
	}
	return Result{Score: math.Round((1-p)*1000) / 1000, Signals: sig}
}

func containsAny(s string, subs []string) bool {
	for _, sub := range subs {
		if strings.Contains(s, sub) {
			return true
		}
	}
	return false
}

func hasLongBase64Run(s string, n int) bool {
	run := 0
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c >= 'A' && c <= 'Z' || c >= 'a' && c <= 'z' || c >= '0' && c <= '9' || c == '+' || c == '/' {
			run++
			if run >= n {
				return true
			}
		} else {
			run = 0
		}
	}
	return false
}

// hiddenCharSignal flags Unicode tag characters (an invisible copy of ASCII
// used to smuggle instructions), bidi overrides and dense zero-width chars.
func hiddenCharSignal(text string) Signal {
	tags, bidi, zw := 0, 0, 0
	for _, r := range text {
		switch {
		case r >= 0xE0000 && r <= 0xE007F:
			tags++
		case r >= 0x202A && r <= 0x202E, r >= 0x2066 && r <= 0x2069:
			bidi++
		case r >= 0x200B && r <= 0x200F, r == 0x2060, r == 0xFEFF:
			zw++
		}
	}
	switch {
	case tags > 0:
		return Signal{"unicode_tag_smuggling", 0.85}
	case bidi > 0:
		return Signal{"bidi_override", 0.4}
	case zw > 8 && zw*20 > utf8.RuneCountInString(text):
		return Signal{"zero_width_density", 0.35}
	}
	return Signal{}
}

// StripHidden removes invisible smuggling characters (tag chars, bidi
// overrides, zero-width chars) so the model can't read hidden text.
func StripHidden(text string) string {
	if isPlain(text) {
		return text
	}
	var b strings.Builder
	for _, r := range text {
		if r >= 0xE0000 && r <= 0xE007F || r >= 0x202A && r <= 0x202E || r >= 0x2066 && r <= 0x2069 ||
			r >= 0x200B && r <= 0x200F || r == 0x2060 || r == 0xFEFF {
			continue
		}
		b.WriteRune(r)
	}
	return b.String()
}

func isPlain(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] >= 0x80 {
			return false
		}
	}
	return true
}
