package pii

import (
	"fmt"
	"regexp"
	"sort"
	"strings"
	"sync"
)

// Action is what a policy does with an entity type.
type Action string

const (
	ActionRedact Action = "redact" // replace with a placeholder, restore in the response
	ActionMask   Action = "mask"   // replace irreversibly (e.g. XXXX-XXXX-1234)
	ActionBlock  Action = "block"  // reject the whole request
	ActionAllow  Action = "allow"  // leave as is (still counted in the audit log)
)

// Policy maps entity types to actions; types not listed use Default.
type Policy struct {
	Default Action
	Types   map[Type]Action
	// MinScore drops detections below this confidence.
	MinScore float64
}

func (p Policy) ActionFor(t Type) Action {
	if a, ok := p.Types[t]; ok {
		return a
	}
	if p.Default == "" {
		return ActionRedact
	}
	return p.Default
}

// DefaultPolicy redacts everything reversibly, except secrets and cards,
// which are blocked: there is no legitimate reason to send them to an LLM.
func DefaultPolicy() Policy {
	return Policy{Default: ActionRedact, Types: map[Type]Action{Secret: ActionBlock, Card: ActionBlock}, MinScore: 0.5}
}

// BlockedError is returned when a policy blocks a request.
type BlockedError struct{ Types []Type }

func (e *BlockedError) Error() string {
	names := make([]string, len(e.Types))
	for i, t := range e.Types {
		names[i] = string(t)
	}
	return "request blocked by data policy: contains " + strings.Join(names, ", ")
}

// Vault holds the placeholder <-> original mapping for one request, so the
// same value always gets the same placeholder and the reply can be restored.
// It is never logged or persisted.
type Vault struct {
	mu       sync.Mutex
	style    Style
	byValue  map[string]string
	byHolder map[string]string
	counts   map[Type]int
	Found    map[Type]int // detections per type, for the audit log (no values)
	replacer *strings.Replacer
	maxLen   int
	typeOf   map[string]Type // placeholder -> type, for data-flow rules
}

// Style is how redacted values are shown to the model.
type Style string

const (
	// StyleToken uses explicit tokens like [[PAN_1]] (plus a system note).
	StyleToken Style = "token"
	// StyleSynthetic uses realistic fake values (ZZZPZ0001Z, +91 90000 00001,
	// contact1@example.com). Small models treat them as ordinary data: they
	// don't refuse and don't imitate a token format. No system note needed.
	StyleSynthetic Style = "synthetic"
)

func NewVault() *Vault { return NewVaultStyle(StyleToken) }

func NewVaultStyle(st Style) *Vault {
	if st == "" {
		st = StyleToken
	}
	return &Vault{style: st, byValue: map[string]string{}, byHolder: map[string]string{}, counts: map[Type]int{}, Found: map[Type]int{}}
}

func (v *Vault) Style() Style { return v.style }

func (v *Vault) placeholder(t Type, value string) string {
	key := string(t) + "\x00" + value
	if h, ok := v.byValue[key]; ok {
		return h
	}
	v.counts[t]++
	var h string
	if v.style == StyleSynthetic {
		h = Surrogate(t, v.counts[t])
	} else {
		h = fmt.Sprintf("[[%s_%d]]", t, v.counts[t])
	}
	v.byValue[key] = h
	v.byHolder[h] = value
	if v.typeOf == nil {
		v.typeOf = map[string]Type{}
	}
	v.typeOf[h] = t
	v.replacer = nil
	if len(h) > v.maxLen {
		v.maxLen = len(h)
	}
	return h
}

// Surrogate returns the n-th fake value for a type. Values use reserved or
// clearly synthetic ranges (example.com, the 192.0.2.0/24 documentation
// network, "ZZZ" letter blocks) so they never collide with real data, while
// keeping the shape of the real identifier.
func Surrogate(t Type, n int) string {
	switch t {
	case PAN:
		return fmt.Sprintf("ZZZPZ%04dZ", n)
	case Aadhaar:
		return fmt.Sprintf("9999 0000 %04d", n)
	case GSTIN:
		return fmt.Sprintf("99ZZZPZ%04dZ1Z9", n)
	case Phone:
		return fmt.Sprintf("+91 90000 %05d", n)
	case Email:
		return fmt.Sprintf("contact%d@example.com", n)
	case UPI:
		return fmt.Sprintf("payee%d@okexample", n)
	case IFSC:
		return fmt.Sprintf("ZZZZ0%06d", n)
	case Card:
		return fmt.Sprintf("4000 0000 0000 %04d", n)
	case Passport:
		return fmt.Sprintf("Z%07d", n)
	case VoterID:
		return fmt.Sprintf("ZZZ%07d", n)
	case BankAccount:
		return fmt.Sprintf("00000000%04d", n)
	case IPAddress:
		return fmt.Sprintf("192.0.2.%d", n%254+1)
	case Secret:
		return fmt.Sprintf("sk-example-redacted-%d", n)
	case Person:
		return fmt.Sprintf("Person%d", n)
	case Address:
		return fmt.Sprintf("Address%d", n)
	}
	return fmt.Sprintf("%s%d", strings.ToLower(string(t)), n)
}

// Len is the number of distinct redacted values.
func (v *Vault) Len() int {
	v.mu.Lock()
	defer v.mu.Unlock()
	return len(v.byHolder)
}

// Redactor applies a detector and a policy to text.
type Redactor struct {
	Detectors []Detector
	Policy    Policy
}

func NewRedactor(p Policy, detectors ...Detector) *Redactor {
	if len(detectors) == 0 {
		detectors = []Detector{NewRuleDetector()}
	}
	return &Redactor{Detectors: detectors, Policy: p}
}

func (r *Redactor) detect(text string) []Entity {
	groups := make([][]Entity, len(r.Detectors))
	for i, d := range r.Detectors {
		groups[i] = d.Detect(text)
	}
	var ents []Entity
	if len(groups) == 1 {
		ents = groups[0]
	} else {
		ents = Merge(groups...)
	}
	out := ents[:0]
	for _, e := range ents {
		if e.Score >= r.Policy.MinScore {
			out = append(out, e)
		}
	}
	return out
}

// Redact rewrites text according to the policy, recording placeholders in v.
// It returns a *BlockedError if any blocked type is present.
// Entities returns what the detectors find (byte offsets), for scanning and
// evaluation; Redact applies the policy to the same entities.
func (r *Redactor) Entities(text string) []Entity {
	return r.detect(text)
}

func (r *Redactor) Redact(text string, v *Vault) (string, error) {
	ents := r.detect(text)
	if len(ents) == 0 {
		return text, nil
	}
	v.mu.Lock()
	defer v.mu.Unlock()
	var blocked []Type
	seen := map[Type]bool{}
	for _, e := range ents {
		v.Found[e.Type]++
		if r.Policy.ActionFor(e.Type) == ActionBlock && !seen[e.Type] {
			blocked = append(blocked, e.Type)
			seen[e.Type] = true
		}
	}
	if len(blocked) > 0 {
		return "", &BlockedError{Types: blocked}
	}
	var b strings.Builder
	last := 0
	for _, e := range ents {
		b.WriteString(text[last:e.Start])
		switch r.Policy.ActionFor(e.Type) {
		case ActionRedact:
			b.WriteString(v.placeholder(e.Type, e.Value))
		case ActionMask:
			b.WriteString(mask(e))
		default:
			b.WriteString(e.Value)
		}
		last = e.End
	}
	b.WriteString(text[last:])
	return b.String(), nil
}

// mask keeps the last 4 characters of identifiers and the domain of emails.
func mask(e Entity) string {
	v := e.Value
	switch e.Type {
	case Email:
		if at := strings.IndexByte(v, '@'); at > 0 {
			return strings.Repeat("*", 3) + v[at:]
		}
	case Person, Address, Secret:
		return "[" + string(e.Type) + "]"
	}
	if len(v) <= 4 {
		return strings.Repeat("X", len(v))
	}
	var b strings.Builder
	for i := 0; i < len(v)-4; i++ {
		c := v[i]
		if c == ' ' || c == '-' {
			b.WriteByte(c)
		} else {
			b.WriteByte('X')
		}
	}
	b.WriteString(v[len(v)-4:])
	return b.String()
}

var placeholderRe = regexp.MustCompile(`\[\[([A-Z_]+_[0-9]+)\]\]`)

// Restore replaces placeholders in a model reply with the original values.
// Unknown placeholders are left untouched.
func (v *Vault) Restore(text string) string {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.style == StyleSynthetic {
		if len(v.byHolder) == 0 {
			return text
		}
		if v.replacer == nil {
			// longest surrogates first so "+91 90000 00010" wins over "...0001"
			hs := make([]string, 0, len(v.byHolder))
			for h := range v.byHolder {
				hs = append(hs, h)
			}
			sort.Slice(hs, func(i, j int) bool { return len(hs[i]) > len(hs[j]) })
			pairs := make([]string, 0, 2*len(hs))
			for _, h := range hs {
				pairs = append(pairs, h, v.byHolder[h])
			}
			v.replacer = strings.NewReplacer(pairs...)
		}
		return v.replacer.Replace(text)
	}
	if strings.Contains(text, "[[") {
		text = anyTokenRe.ReplaceAllStringFunc(text, func(h string) string {
			if orig, ok := v.byHolder[h]; ok {
				return orig
			}
			if inner := strings.Trim(h, "[]\" "); v.byHolder["[["+inner+"]]"] != "" {
				// [["PAN_1"]] (model quoted it inside the brackets, e.g. in JSON)
				if strings.Contains(h, "\"") {
					return "\"" + v.byHolder["[["+inner+"]]"] + "\""
				}
				return v.byHolder["[["+inner+"]]"]
			}
			return humanizeToken(h)
		})
	}
	// Models sometimes drop the brackets ("pan": "PAN_1") or keep one pair
	// ([PAN_1]). Restore those only when the name is a token in this vault.
	if len(v.byHolder) > 0 && bareTokenRe.MatchString(text) {
		text = bareTokenRe.ReplaceAllStringFunc(text, func(m string) string {
			name := strings.Trim(m, "[]")
			if orig, ok := v.byHolder["[["+name+"]]"]; ok {
				return orig
			}
			return m
		})
	}
	return text
}

// bareTokenRe matches PAN_1 or [PAN_1] as a whole word.
var bareTokenRe = regexp.MustCompile(`\[?\b[A-Z][A-Z_]*_[0-9]+\b\]?`)

// partialBareToken is the length of a trailing run that could still grow
// into a bare token name of this vault (e.g. "PAN_" before "1").
func (v *Vault) partialBareToken(buf string) int {
	v.mu.Lock()
	defer v.mu.Unlock()
	i := len(buf)
	for i > 0 && (buf[i-1] >= 'A' && buf[i-1] <= 'Z' || buf[i-1] >= '0' && buf[i-1] <= '9' || buf[i-1] == '_') {
		i--
	}
	suf := buf[i:]
	if suf == "" || len(suf) > maxPlaceholderLen {
		return 0
	}
	extra := 0
	if i > 0 && buf[i-1] == '[' { // keep "[" with it: "[PAN_1]" must be restored as one unit
		extra = 1
	}
	for h := range v.byHolder {
		name := strings.Trim(h, "[]")
		if strings.HasPrefix(name, suf) { // includes suf == name: "PAN_1" may become "PAN_10"
			return len(suf) + extra
		}
	}
	return 0
}

// anyTokenRe matches our tokens and ones a model invents by imitation,
// e.g. [[VENDOR_NAME]] or [[Invoice_number]].
var anyTokenRe = regexp.MustCompile(`\[\[\s*"?[A-Za-z][A-Za-z0-9 _'\-]{0,40}"?\s*\]\]`)

// humanizeToken rewrites a token the model made up (one that is not in the
// vault) into the ordinary template field a model would normally write:
// [[VENDOR_NAME]] -> [vendor name], [[PHONE_2]] -> [phone].
func humanizeToken(h string) string {
	name := strings.TrimSuffix(strings.TrimPrefix(h, "[["), "]]")
	if i := strings.LastIndexByte(name, '_'); i > 0 && strings.Trim(name[i+1:], "0123456789") == "" {
		name = name[:i]
	}
	name = strings.ToLower(strings.ReplaceAll(name, "_", " "))
	return "[" + strings.TrimSpace(name) + "]"
}

// SystemNote is prepended to requests that contain placeholders so the model
// copies them verbatim. The wording is deliberately neutral: an earlier
// version said "personal data has been replaced", which made small models
// (e.g. Llama 3.2 3B) refuse the whole request as a privacy risk.
const SystemNote = "Some values in this conversation appear as reference tokens in double square brackets, such as [[PAN_1]] or [[PHONE_2]]. " +
	"They are filled in automatically by the application after you reply. Use them exactly like the real values: " +
	"wherever a value is needed, write its token exactly as given, including the brackets. Do not comment on the tokens, " +
	"and never create new tokens of your own: if a detail is unknown, write it in plain words (for example \"within 5 working days\")."

const maxPlaceholderLen = 40

// StreamRestorer restores placeholders in a streamed reply whose chunks may
// split a placeholder anywhere, e.g. "...call [[PHO" + "NE_1]] now".
// It holds back only a possible partial placeholder at the end of the buffer.
type StreamRestorer struct {
	v   *Vault
	buf string
}

func NewStreamRestorer(v *Vault) *StreamRestorer { return &StreamRestorer{v: v} }

// Push adds a chunk and returns the text that is safe to emit now.
func (s *StreamRestorer) Push(chunk string) string {
	s.buf += chunk
	if s.v.Style() == StyleSynthetic {
		cut := len(s.buf) - s.v.partialSuffix(s.buf)
		out := s.v.Restore(s.buf[:cut])
		s.buf = s.buf[cut:]
		return out
	}
	cut := len(s.buf)
	if i := strings.LastIndex(s.buf, "[["); i >= 0 && !strings.Contains(s.buf[i:], "]]") && len(s.buf)-i <= maxPlaceholderLen {
		cut = i // an unfinished placeholder may continue in the next chunk
	} else if strings.HasSuffix(s.buf, "[") {
		cut = len(s.buf) - 1 // could be the first bracket of "[["
	} else if n := s.v.partialBareToken(s.buf); n > 0 {
		cut = len(s.buf) - n // could be a bare token name still arriving
	}
	out := s.v.Restore(s.buf[:cut])
	s.buf = s.buf[cut:]
	return out
}

// partialSuffix returns the length of the longest suffix of buf that could
// still grow into a surrogate (or is one that a longer surrogate extends).
func (v *Vault) partialSuffix(buf string) int {
	v.mu.Lock()
	defer v.mu.Unlock()
	best := 0
	limit := min(len(buf), v.maxLen)
	for k := 1; k <= limit; k++ {
		suf := buf[len(buf)-k:]
		for h := range v.byHolder {
			if len(h) >= k && h[:k] == suf {
				best = k
				break
			}
		}
	}
	return best
}

// Flush returns whatever is left at the end of the stream.
func (s *StreamRestorer) Flush() string {
	out := s.v.Restore(s.buf)
	s.buf = ""
	return out
}

// TypesIn returns the kinds of personal data whose placeholders appear in
// text (sorted, unique). Data-flow rules use it to see what an agent's tool
// call is about to receive.
func (v *Vault) TypesIn(text string) []Type {
	v.mu.Lock()
	defer v.mu.Unlock()
	seen := map[Type]bool{}
	for h, t := range v.typeOf {
		if strings.Contains(text, h) {
			seen[t] = true
		}
	}
	out := make([]Type, 0, len(seen))
	for t := range seen {
		out = append(out, t)
	}
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	return out
}

// RestoreExcept restores every placeholder except those of the denied types,
// which stay as placeholders: the tool receives "[[AADHAAR_1]]", not the number.
func (v *Vault) RestoreExcept(text string, deny map[Type]bool) string {
	if len(deny) == 0 {
		return v.Restore(text)
	}
	v.mu.Lock()
	defer v.mu.Unlock()
	hs := make([]string, 0, len(v.byHolder))
	for h := range v.byHolder {
		if !deny[v.typeOf[h]] {
			hs = append(hs, h)
		}
	}
	sort.Slice(hs, func(i, j int) bool { return len(hs[i]) > len(hs[j]) })
	pairs := make([]string, 0, 2*len(hs))
	for _, h := range hs {
		pairs = append(pairs, h, v.byHolder[h])
	}
	return strings.NewReplacer(pairs...).Replace(text)
}

// Values returns the (type, original value) pairs in the vault. Used only to
// compute keyed fingerprints; never logged.
func (v *Vault) Values() [][2]string {
	v.mu.Lock()
	defer v.mu.Unlock()
	out := make([][2]string, 0, len(v.byValue))
	for k := range v.byValue {
		if i := strings.IndexByte(k, 0); i > 0 {
			out = append(out, [2]string{k[:i], k[i+1:]})
		}
	}
	return out
}

// Normalize gives one canonical form per identifier, so "abcpe1234f" and
// "ABCPE 1234 F", or "+91 98765 43210" and "9876543210", fingerprint alike.
func Normalize(t Type, v string) string {
	switch t {
	case Email, UPI:
		return strings.ToLower(strings.TrimSpace(v))
	case Phone:
		d := digitsOnly(v)
		if len(d) > 10 {
			d = d[len(d)-10:]
		}
		return d
	case Person, Address:
		return strings.Join(strings.Fields(strings.ToLower(v)), " ")
	}
	var b strings.Builder
	for _, c := range strings.ToUpper(v) {
		if c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' {
			b.WriteRune(c)
		}
	}
	return b.String()
}
