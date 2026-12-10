// Package pii finds personal and secret data in text, with emphasis on
// Indian identifiers. Identifiers with a checksum (Aadhaar, GSTIN, cards)
// are validated, and weak patterns (passport, voter ID, bank account) are
// only reported when a context keyword is nearby, which keeps false
// positives low enough to run on every request.
package pii

import (
	"regexp"
	"sort"
	"strings"
)

type Type string

const (
	Aadhaar     Type = "AADHAAR"
	PAN         Type = "PAN"
	GSTIN       Type = "GSTIN"
	UPI         Type = "UPI_ID"
	IFSC        Type = "IFSC"
	Phone       Type = "PHONE"
	Email       Type = "EMAIL"
	Card        Type = "CARD"
	Passport    Type = "PASSPORT"
	VoterID     Type = "VOTER_ID"
	BankAccount Type = "BANK_ACCOUNT"
	IPAddress   Type = "IP_ADDRESS"
	Secret      Type = "SECRET"
	// context-dependent identifiers (added after the whole-system blind test)
	DOB            Type = "DATE_OF_BIRTH"
	Date           Type = "DATE"
	OtherID        Type = "OTHER_ID" // a personal record number with no more specific type
	Age            Type = "AGE"
	PatientID      Type = "PATIENT_ID"
	PolicyNumber   Type = "POLICY_NUMBER"
	EmployeeID     Type = "EMPLOYEE_ID"
	CustomerID     Type = "CUSTOMER_ID"
	UAN            Type = "UAN"
	DrivingLicense Type = "DRIVING_LICENSE"
	VehicleReg     Type = "VEHICLE_REGISTRATION"
	Person         Type = "PERSON"  // from the ML detector (milestone 2)
	Address        Type = "ADDRESS" // from the ML detector (milestone 2)
)

// AllTypes lists the built-in types in a stable order.
var AllTypes = []Type{Aadhaar, PAN, GSTIN, UPI, IFSC, Phone, Email, Card, Passport, VoterID, BankAccount, IPAddress, Secret,
	DOB, Date, OtherID, Age, PatientID, PolicyNumber, EmployeeID, CustomerID, UAN, DrivingLicense, VehicleReg, Person, Address}

// Entity is one detected span. Start/End are byte offsets into the text.
type Entity struct {
	Type  Type
	Start int
	End   int
	Value string
	// Score is the detector's confidence in [0,1]. Checksum-validated
	// matches score 0.99; context-dependent matches lower.
	Score float64
}

// Detector finds entities of one or more types.
type Detector interface {
	Detect(text string) []Entity
}

type rule struct {
	typ      Type
	re       *regexp.Regexp
	validate func(match string) bool
	context  []string // if set, one of these must appear within contextWindow bytes before the match
	score    float64
	priority int // higher wins when spans overlap
	scope    scope
	// anycase also matches lower/mixed-case tokens ("abcpe1234f"), upper-cased
	// before the regex and validation run
	anycase bool
	// keywords: a full-text rule runs only if one appears (cheap prefilter);
	// the value is the regex's first non-empty capture group
	keywords []string
	// windowFn adds candidate windows for keyword-less patterns (state codes, "45/M")
	windowFn func(text string) [][2]int
}

// scope limits where a rule's regex runs. Instead of scanning the whole
// text with every regex, one linear pass extracts candidate windows
// (digit runs, upper-case tokens, the area around '@'), and each rule only
// runs on the windows that could contain a match.
type scope int

const (
	scopeFull    scope = iota // whole text (after a cheap substring prefilter)
	scopeDigits               // runs of digits/spaces/hyphens/+ with >= 9 digits
	scopeUpper                // tokens of [A-Z0-9] with length 8-15
	scopeAt                   // the email/UPI-shaped window around each '@'
	scopeKeyword              // whole text, only if one of the rule's keywords appears
)

const contextWindow = 48

// RuleDetector is the deterministic detector: regex + checksum + context.
type RuleDetector struct {
	rules []rule
}

var (
	reAadhaar  = regexp.MustCompile(`[2-9][0-9]{3}[ -]?[0-9]{4}[ -]?[0-9]{4}`)
	rePAN      = regexp.MustCompile(`[A-Z]{3}[ABCFGHJLPT][A-Z][0-9]{4}[A-Z]`)
	reGSTIN    = regexp.MustCompile(`[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]`)
	reEmail    = regexp.MustCompile(`[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}`)
	reUPI      = regexp.MustCompile(`[A-Za-z0-9._\-]{2,64}@[A-Za-z][A-Za-z0-9]{1,30}`)
	reIFSC     = regexp.MustCompile(`[A-Z]{4}0[A-Z0-9]{6}`)
	rePhone    = regexp.MustCompile(`(?:\+91[ \-]?|\b91[ \-]?|\b0)?[6-9][0-9]{4}[ \-]?[0-9]{5}`)
	reCard     = regexp.MustCompile(`[0-9](?:[ \-]?[0-9]){12,18}`)
	rePassport = regexp.MustCompile(`[A-PR-WY][1-9][0-9] ?[0-9]{4}[1-9]`)
	reVoter    = regexp.MustCompile(`[A-Z]{3}[0-9]{7}`)
	reAccount  = regexp.MustCompile(`[0-9]{9,18}|[0-9]{2,6}(?:[ \-][0-9]{2,6}){1,5}`)

	// context-dependent identifiers: keyword, optional "no./number/:", value
	reDOB       = regexp.MustCompile(`(?i)\b(?:dob|d\.o\.b\.?|date\s*of\s*birth|birth\s*date|born\s*on)(?:\s+(?:is|was))?\s*[:\-]?\s*(\d{1,2}(?:st|nd|rd|th)?[\s/\-.]+(?:\d{1,2}|jan[a-z]*|feb[a-z]*|mar[a-z]*|apr[a-z]*|may|jun[a-z]*|jul[a-z]*|aug[a-z]*|sep[a-z]*|oct[a-z]*|nov[a-z]*|dec[a-z]*)[\s/\-.,]+\d{2,4}|\d{4}-\d{2}-\d{2})`)
	reAge       = regexp.MustCompile(`(?i)\b(?:aged?\s*[:\-]?\s*(\d{1,3})\b|(\d{1,3})\s*(?:yrs?|years?)(?:\s*old)?\b|(\d{1,3})\s?[/]?\s?[MF]\b)`)
	rePatientID = regexp.MustCompile(`(?i)\b(?:patient\s*(?:id|no\.?|number)|uhid|mrn|ip\s*no\.?|op\s*no\.?|hospital\s*(?:id|no\.?)|reg(?:istration)?\s*no\.?)(?:\s+(?:is|was))?\s*[:#\-]?\s*([A-Za-z0-9][A-Za-z0-9\-/]{2,19})`)
	rePolicy    = regexp.MustCompile(`(?i)\bpolicy\s*(?:no\.?|number|num|#)?(?:\s+(?:is|was))?\s*[:#\-]?\s*([A-Za-z0-9][A-Za-z0-9\-/]{4,24})`)
	reEmployee  = regexp.MustCompile(`(?i)\b(?:emp(?:loyee)?\s*(?:id|code|no\.?|number)|staff\s*(?:id|no\.?))(?:\s+(?:is|was))?\s*[:#\-]?\s*([A-Za-z0-9][A-Za-z0-9\-/]{2,19})`)
	reCustomer  = regexp.MustCompile(`(?i)\b(?:cust(?:omer)?\s*(?:id|no\.?|number)|crn|cif\s*(?:no\.?|number)?|client\s*id)(?:\s+(?:is|was))?\s*[:#\-]?\s*([A-Za-z0-9][A-Za-z0-9\-/]{3,19})`)
	reUAN       = regexp.MustCompile(`(?i)\buan\s*(?:no\.?|number)?(?:\s+(?:is|was))?\s*[:#\-]?\s*([0-9](?:[ \-]?[0-9]){11})`)
	// a full date: 14/06/1988, 12-08-2022, 2026-12-09, 3 March 2026, 3rd Mar
	reDate    = regexp.MustCompile(`(?i)\b(\d{1,2}[/\-.]\d{1,2}[/\-.](?:19|20)\d{2}|(?:19|20)\d{2}-\d{1,2}-\d{1,2}|\d{1,2}(?:st|nd|rd|th)?\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?(?:,?\s+(?:19|20)\d{2})?)\b`)
	reDL      = regexp.MustCompile(`(?i)\b([A-Z]{2}[0-9]{2}[ \-]?(?:19|20)[0-9]{2}[ \-]?[0-9]{7})\b`)
	reVehicle = regexp.MustCompile(`(?i)\b([A-Z]{2}[ \-]?[0-9]{1,2}[ \-]?[A-Z]{1,3}[ \-]?[0-9]{4}|[0-9]{2}[ ]?BH[ ]?[0-9]{4}[ ]?[A-Z]{1,2})\b`)
	reIPv4    = regexp.MustCompile(`(?:(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\.){3}(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])`)
	reSecret  = regexp.MustCompile(`sk-ant-[A-Za-z0-9_\-]{20,}|sk-(?:proj-)?[A-Za-z0-9_\-]{20,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36,}|AIza[0-9A-Za-z_\-]{35}|xox[abprs]-[A-Za-z0-9\-]{10,}|eyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----`)
)

func NewRuleDetector() *RuleDetector {
	return &RuleDetector{rules: []rule{
		{typ: Secret, re: reSecret, score: 0.95, priority: 100},
		{typ: Email, re: reEmail, score: 0.99, priority: 90, scope: scopeAt},
		{typ: Card, re: reCard, validate: validCard, score: 0.97, priority: 85, scope: scopeDigits},
		{typ: GSTIN, re: reGSTIN, validate: validGSTIN, score: 0.99, priority: 80, scope: scopeUpper},
		{typ: Aadhaar, re: reAadhaar, validate: validAadhaar, score: 0.99, priority: 75, scope: scopeDigits},
		{typ: PAN, re: rePAN, score: 0.95, priority: 70, scope: scopeUpper, anycase: true},
		{typ: UPI, re: reUPI, validate: validUPI, score: 0.9, priority: 65, scope: scopeAt},
		{typ: IFSC, re: reIFSC, score: 0.9, priority: 60, scope: scopeUpper},
		{typ: Phone, re: rePhone, validate: validPhone, score: 0.9, priority: 55, scope: scopeDigits},
		{typ: Passport, re: rePassport, context: []string{"passport"}, score: 0.85, priority: 50, scope: scopeUpper},
		{typ: VoterID, re: reVoter, context: []string{"voter", "epic"}, score: 0.85, priority: 45, scope: scopeUpper},
		{typ: BankAccount, re: reAccount, validate: validAccount, context: accountWords, score: 0.8, priority: 40, scope: scopeDigits},
		{typ: DrivingLicense, re: reDL, validate: validStateCode, windowFn: stateWindows, score: 0.85, priority: 62, scope: scopeKeyword},
		{typ: VehicleReg, re: reVehicle, validate: validStateCode, windowFn: stateWindows, score: 0.8, priority: 61, scope: scopeKeyword},
		{typ: UAN, re: reUAN, keywords: []string{"uan"}, score: 0.85, priority: 59, scope: scopeKeyword},
		{typ: DOB, re: reDOB, keywords: []string{"dob", "d.o.b", "birth", "born"}, score: 0.85, priority: 58, scope: scopeKeyword},
		{typ: PatientID, re: rePatientID, validate: hasDigit, keywords: []string{"patient", "uhid", "mrn", "ip no", "op no", "hospital", "reg"}, score: 0.8, priority: 57, scope: scopeKeyword},
		{typ: PolicyNumber, re: rePolicy, validate: hasDigit, keywords: []string{"policy"}, score: 0.8, priority: 57, scope: scopeKeyword},
		{typ: EmployeeID, re: reEmployee, validate: hasDigit, keywords: []string{"emp", "staff"}, score: 0.8, priority: 57, scope: scopeKeyword},
		{typ: CustomerID, re: reCustomer, validate: hasDigit, keywords: []string{"cust", "crn", "cif", "client"}, score: 0.8, priority: 57, scope: scopeKeyword},
		{typ: Date, re: reDate, validate: validDate, windowFn: dateWindows, keywords: monthWords, score: 0.75, priority: 21, scope: scopeKeyword},
		{typ: Age, re: reAge, validate: validAge, keywords: []string{"age", "yr", "year"}, windowFn: sexWindows, score: 0.7, priority: 20, scope: scopeKeyword},
		{typ: IPAddress, re: reIPv4, score: 0.9, priority: 30},
	}}
}

var (
	accountWords = []string{"account", "a/c", "acct", "acc no", "acc.", "ac no", "a.c.", "khata", "savings", "current a"}
	aadhaarWords = []string{"aadhaar", "aadhar", "adhar", "uid", "uidai"}
	// a 12-digit number right after these is a reference, not an Aadhaar
	// (random 12-digit numbers pass the Verhoeff check 1 time in 10)
	notIDWords = []string{"transaction", "txn", "ref", "utr", "order", "rrn", "invoice", "ticket"}
)

func (d *RuleDetector) Detect(text string) []Entity {
	w := scanWindows(text)
	var cands []cand
	lower := strings.ToLower(text)
	cands = append(cands, genericIDs(text, lower)...)
	for _, r := range d.rules {
		var spans [][2]int
		switch r.scope {
		case scopeDigits:
			spans = w.digits
		case scopeUpper:
			spans = w.upper
		case scopeAt:
			spans = w.at
		case scopeKeyword:
			// run only in small windows around each keyword / anchor
			spans = keywordWindows(lower, r.keywords)
			if r.windowFn != nil {
				spans = append(spans, r.windowFn(text)...)
			}
			if len(spans) == 0 {
				continue
			}
			spans = mergeWindows(spans)
		default:
			if !prefilter(r.typ, text, w) {
				continue
			}
			spans = [][2]int{{0, len(text)}}
		}
		add := func(s, e int, m string, score float64) {
			if !boundaryOK(text, s, e) {
				return
			}
			if r.typ == IPAddress && dottedContinues(text, s, e) {
				return
			}
			if r.validate != nil && !r.validate(m) {
				return
			}
			if len(r.context) > 0 && !hasContext(lower, s, r.context) {
				return
			}
			// a checksum-valid 12-digit number after "a/c" is an account number,
			// unless the text also says Aadhaar
			if r.typ == Aadhaar && !hasContext(lower, s, aadhaarWords) &&
				(hasContext(lower, s, accountWords) || hasNearContext(lower, s, notIDWords)) {
				return
			}
			cands = append(cands, cand{Entity{Type: r.typ, Start: s, End: e, Value: text[s:e], Score: score}, r.priority})
		}
		for _, sp := range spans {
			sub := text[sp[0]:sp[1]]
			if r.scope == scopeKeyword {
				for _, loc := range r.re.FindAllStringSubmatchIndex(sub, -1) {
					// \b at a window edge is not a word boundary in the full text
					if ms := sp[0] + loc[0]; ms > 0 && isWordByte(text[ms-1]) && isWordByte(text[ms]) {
						continue
					}
					gs, ge := loc[0], loc[1]
					for g := 2; g+1 < len(loc); g += 2 {
						if loc[g] >= 0 {
							gs, ge = loc[g], loc[g+1]
							break
						}
					}
					s, e := sp[0]+gs, sp[0]+ge
					add(s, e, strings.ToUpper(text[s:e]), r.score)
				}
				continue
			}
			for _, loc := range r.re.FindAllStringIndex(sub, -1) {
				s, e := sp[0]+loc[0], sp[0]+loc[1]
				add(s, e, text[s:e], r.score)
			}
		}
		if r.anycase {
			// lower/mixed-case tokens: match the upper-cased token, keep the
			// original offsets (ASCII upper-casing keeps the length)
			for _, sp := range w.mixed {
				up := strings.ToUpper(text[sp[0]:sp[1]])
				for _, loc := range r.re.FindAllStringIndex(up, -1) {
					s, e := sp[0]+loc[0], sp[0]+loc[1]
					add(s, e, up[loc[0]:loc[1]], r.score-0.05)
				}
			}
		}
	}
	return resolve(cands)
}

// hasNearContext: like hasContext but within 24 bytes, for words directly
// in front ("Transaction ID 4389...").
func hasNearContext(lower string, start int, words []string) bool {
	return containsAny(lower[max(0, start-24):start], words)
}

var genericNounType = map[string]Type{"patient": PatientID, "hospital": PatientID, "admission": PatientID,
	"inpatient": PatientID, "outpatient": PatientID, "customer": CustomerID, "client": CustomerID,
	"member": CustomerID, "membership": CustomerID, "subscriber": CustomerID, "consumer": CustomerID,
	"beneficiary": CustomerID, "applicant": OtherID, "insured": PolicyNumber, "policyholder": PolicyNumber,
	"employee": EmployeeID, "staff": EmployeeID, "student": OtherID, "my": OtherID, "your": OtherID,
	"his": OtherID, "her": OtherID, "their": OtherID}

// Words between the noun and "number" that make it a request or document
// number, not a person's record ("my order ID", "his ticket no."), or a
// type that a specific rule already handles.
var notPersonalRecord = map[string]bool{"order": true, "ticket": true, "transaction": true, "txn": true,
	"invoice": true, "application": true, "case": true, "tracking": true, "project": true, "request": true,
	"complaint": true, "reference": true, "phone": true, "mobile": true, "contact": true, "account": true,
	"pan": true, "aadhaar": true, "aadhar": true, "passport": true, "voter": true, "card": true, "registration": true,
	"vehicle": true, "licence": true, "license": true, "policy": true, "uan": true, "pf": true, "upi": true,
	"service": true, "helpline": true, "toll": true, "of": true}

var idLabels = []string{"id", "no", "number", "num", "code", "ref", "reference", "#"}

// genericIDs finds personal record numbers phrased in ways the specific
// rules do not list: a record noun (or a possessive) up to three words before
// a label ("id", "no.", "number", "code"), then a value with 3+ digits. Plain
// string scanning, no regex (the label words are common, so this must be
// cheap). The noun picks the type; priority is below the specific rules.
func genericIDs(text, lower string) []cand {
	var out []cand
	n := len(lower)
	for _, lab := range idLabels {
		for from := 0; ; {
			i := strings.Index(lower[from:], lab)
			if i < 0 {
				break
			}
			i += from
			from = i + len(lab)
			end := i + len(lab)
			if lab != "#" && ((i > 0 && isWordByte(lower[i-1])) || (end < n && isWordByte(lower[end]))) {
				continue
			}
			// the noun: up to three words back
			prev := strings.Fields(lower[max(0, i-48):i])
			if len(prev) > 0 && i-48 > 0 {
				prev = prev[1:] // the first field may be a cut-off word
			}
			typ, found := Type(""), false
			for k := 1; k <= 3 && k <= len(prev) && !found; k++ {
				w := strings.TrimSuffix(strings.Trim(prev[len(prev)-k], ".,:;()"), "'s")
				t, ok := genericNounType[w]
				if !ok {
					continue
				}
				found, typ = true, t
				for _, m := range prev[len(prev)-k+1:] {
					m = strings.Trim(m, ".,:;()")
					if notPersonalRecord[m] {
						found = false
					}
					switch m { // "my patient number", "your employee code"
					case "patient", "hospital", "uhid", "mrn":
						typ = PatientID
					case "customer", "member", "membership", "client":
						typ = CustomerID
					case "employee", "staff", "emp":
						typ = EmployeeID
					}
				}
			}
			if !found {
				continue
			}
			// the value: skip ".", spaces, "is"/"was", one of ":#-="
			j := end
			if j < n && lower[j] == '.' {
				j++
			}
			for j < n && lower[j] == ' ' {
				j++
			}
			for _, fill := range []string{"is ", "was "} {
				if strings.HasPrefix(lower[j:], fill) {
					j += len(fill)
				}
			}
			for j < n && (lower[j] == ' ' || lower[j] == ':' || lower[j] == '#' || lower[j] == '-' || lower[j] == '=') {
				j++
			}
			k, digits := j, 0
			for k < n && k-j < 24 && (isWordByte(lower[k]) && lower[k] != '_' || lower[k] == '-' || lower[k] == '/') {
				if lower[k] >= '0' && lower[k] <= '9' {
					digits++
				}
				k++
			}
			for k > j && (lower[k-1] == '-' || lower[k-1] == '/') { // no trailing separator
				k--
			}
			if digits < 3 || k == j || !boundaryOK(text, j, k) {
				continue
			}
			out = append(out, cand{Entity{Type: typ, Start: j, End: k, Value: text[j:k], Score: 0.75}, 50})
		}
	}
	return out
}

func containsAny(s string, words []string) bool {
	for _, w := range words {
		if strings.Contains(s, w) {
			return true
		}
	}
	return false
}

func hasDigit(s string) bool { return strings.ContainsAny(s, "0123456789") }

var monthWords = []string{"jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"}

// validDate: day 1-31 and month 1-12 for numeric dates (dd/mm/yyyy, the
// Indian order, or yyyy-mm-dd); month-name dates are already constrained.
func validDate(m string) bool {
	parts := strings.FieldsFunc(m, func(r rune) bool { return r == '/' || r == '-' || r == '.' })
	if len(parts) != 3 {
		return true // "3 March 2026"
	}
	num := func(s string) int {
		n := 0
		for _, c := range s {
			if c < '0' || c > '9' {
				return -1
			}
			n = n*10 + int(c-'0')
		}
		return n
	}
	d, mo := num(parts[0]), num(parts[1])
	if len(parts[0]) == 4 { // yyyy-mm-dd
		d, mo = num(parts[2]), num(parts[1])
	}
	return d >= 1 && d <= 31 && mo >= 1 && mo <= 12
}

// dateWindows: around "12/08", "12-08", "12.08" shapes.
func dateWindows(text string) [][2]int {
	var out [][2]int
	n := len(text)
	digit := func(b byte) bool { return b >= '0' && b <= '9' }
	for i := 1; i+1 < n; i++ {
		if (text[i] == '/' || text[i] == '-' || text[i] == '.') && digit(text[i-1]) && digit(text[i+1]) {
			out = append(out, [2]int{max(0, i-5), min(n, i+9)})
		}
	}
	return out
}

func validAge(m string) bool {
	n := 0
	for _, c := range m {
		if c < '0' || c > '9' {
			return false
		}
		n = n*10 + int(c-'0')
	}
	return n >= 1 && n <= 120
}

// keywordWindows: a little before (for "54 yrs") and after each keyword.
func keywordWindows(lower string, words []string) [][2]int {
	var out [][2]int
	for _, w := range words {
		for from := 0; ; {
			i := strings.Index(lower[from:], w)
			if i < 0 {
				break
			}
			i += from
			out = append(out, [2]int{max(0, i-12), min(len(lower), i+len(w)+48)})
			from = i + len(w)
		}
	}
	return out
}

// stateWindows: a state code at a word start followed by a digit ("MH 12",
// "ka01"), or a Bharat-series "22 BH".
func stateWindows(text string) [][2]int {
	var out [][2]int
	n := len(text)
	digit := func(b byte) bool { return b >= '0' && b <= '9' }
	for i := 0; i+2 < n; i++ {
		if i > 0 && isWordByte(text[i-1]) {
			continue
		}
		if isStateCode(text[i], text[i+1]) {
			j := i + 2
			if j < n && (text[j] == ' ' || text[j] == '-') {
				j++
			}
			if j < n && digit(text[j]) {
				out = append(out, [2]int{i, min(n, i+24)})
			}
		} else if digit(text[i]) && digit(text[i+1]) {
			j := i + 2
			if j < n && text[j] == ' ' {
				j++
			}
			if j+1 < n && (text[j] == 'B' || text[j] == 'b') && (text[j+1] == 'H' || text[j+1] == 'h') {
				out = append(out, [2]int{i, min(n, i+16)})
			}
		}
	}
	return out
}

// sexWindows: "54F", "45/M", "30 M" as written in clinical notes.
func sexWindows(text string) [][2]int {
	var out [][2]int
	n := len(text)
	digit := func(b byte) bool { return b >= '0' && b <= '9' }
	for i := 1; i < n; i++ {
		if (text[i] != 'M' && text[i] != 'F') || (i+1 < n && isWordByte(text[i+1])) {
			continue
		}
		p := i - 1
		if text[p] == ' ' || text[p] == '/' {
			p--
		}
		if p >= 0 && digit(text[p]) {
			out = append(out, [2]int{max(0, i-8), i + 1})
		}
	}
	return out
}

func mergeWindows(w [][2]int) [][2]int {
	sort.Slice(w, func(i, j int) bool { return w[i][0] < w[j][0] })
	out := w[:0:0]
	for _, x := range w {
		if len(out) > 0 && x[0] <= out[len(out)-1][1] {
			out[len(out)-1][1] = max(out[len(out)-1][1], x[1])
			continue
		}
		out = append(out, x)
	}
	return out
}

func validAccount(m string) bool {
	n := len(digitsOnly(m))
	return n >= 9 && n <= 18
}

var stateTable [26][26]bool // [first letter][second letter], upper case

func init() {
	for _, c := range strings.Fields("AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD OR PB PY RJ SK TN TR TS UK UA UP WB") {
		stateTable[c[0]-'A'][c[1]-'A'] = true
	}
}

func upperIdx(b byte) int {
	switch {
	case b >= 'A' && b <= 'Z':
		return int(b - 'A')
	case b >= 'a' && b <= 'z':
		return int(b - 'a')
	}
	return -1
}

func isStateCode(a, b byte) bool {
	i, j := upperIdx(a), upperIdx(b)
	return i >= 0 && j >= 0 && stateTable[i][j]
}

// validStateCode: driving licences and vehicle numbers start with a state
// code (MH, KA, DL ...); Bharat-series vehicles start with two digits.
func validStateCode(m string) bool {
	m = strings.ToUpper(m)
	if len(m) >= 2 && m[0] >= '0' && m[0] <= '9' {
		return strings.Contains(m, "BH")
	}
	return len(m) >= 2 && isStateCode(m[0], m[1])
}

type windows struct {
	digits, upper, at [][2]int
	mixed             [][2]int // [A-Za-z0-9] tokens of length 8-15 with a lower-case letter and a digit
	dots              int
}

// scanWindows makes one pass over the text and returns candidate windows.
func scanWindows(text string) windows {
	var w windows
	n := len(text)
	isDigit := func(b byte) bool { return b >= '0' && b <= '9' }
	isUpperAlnum := func(b byte) bool { return b >= 'A' && b <= 'Z' || isDigit(b) }
	isLocal := func(b byte) bool { return isWordByte(b) || b == '.' || b == '%' || b == '+' || b == '-' }
	for i := 0; i < n; {
		c := text[i]
		switch {
		case isDigit(c) || c == '+':
			// digit run allowing single spaces/hyphens between digit groups
			start, digits, j := i, 0, i
			for j < n {
				if isDigit(text[j]) {
					digits++
					j++
				} else if (text[j] == ' ' || text[j] == '-' || text[j] == '+') && j+1 < n && isDigit(text[j+1]) {
					j++
				} else {
					break
				}
			}
			if digits >= 9 {
				w.digits = append(w.digits, [2]int{start, j})
			}
			if j == i {
				j++
			}
			// an upper-case token may also start with digits (GSTIN)
			if k := i; true {
				for k < n && isUpperAlnum(text[k]) {
					k++
				}
				if k-i >= 8 && k-i <= 15 && k > j-1 {
					w.upper = append(w.upper, [2]int{i, k})
					j = max(j, k)
				}
			}
			i = j
		case c >= 'A' && c <= 'Z':
			j := i
			for j < n && isUpperAlnum(text[j]) {
				j++
			}
			if j-i >= 8 && j-i <= 15 {
				w.upper = append(w.upper, [2]int{i, j})
			}
			i = j
		case c == '@':
			s := i
			for s > 0 && isLocal(text[s-1]) {
				s--
			}
			e := i + 1
			for e < n && (isWordByte(text[e]) || text[e] == '.' || text[e] == '-') {
				e++
			}
			if s < i && e > i+1 {
				w.at = append(w.at, [2]int{s, e})
			}
			i = e
		default:
			if c == '.' && i > 0 && i+1 < n && isDigit(text[i-1]) && isDigit(text[i+1]) {
				w.dots++ // a dot between digits, as in an IP address
			}
			i++
		}
	}
	// second, simple pass: lower/mixed-case alphanumeric tokens
	for i := 0; i < n; {
		if !isWordByte(text[i]) || text[i] == '_' {
			i++
			continue
		}
		j, lowerSeen, digitSeen := i, false, false
		for j < n && (text[j] >= 'a' && text[j] <= 'z' || text[j] >= 'A' && text[j] <= 'Z' || isDigit(text[j])) {
			lowerSeen = lowerSeen || text[j] >= 'a' && text[j] <= 'z'
			digitSeen = digitSeen || isDigit(text[j])
			j++
		}
		if j == i {
			i++
			continue
		}
		if lowerSeen && digitSeen && j-i >= 8 && j-i <= 15 {
			w.mixed = append(w.mixed, [2]int{i, j})
		}
		i = j
	}
	return w
}

// prefilter cheaply rules out full-text regexes that cannot match.
func prefilter(t Type, text string, w windows) bool {
	switch t {
	case Secret:
		for _, p := range []string{"sk-", "AKIA", "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "AIza", "xox", "eyJ", "PRIVATE KEY"} {
			if strings.Contains(text, p) {
				return true
			}
		}
		return false
	case IPAddress:
		return w.dots >= 3
	}
	return true
}

type cand struct {
	Entity
	priority int
}

// resolve keeps the best non-overlapping entities: higher priority first,
// then longer spans. E.g. a GSTIN contains a PAN; the GSTIN wins.
func resolve(cands []cand) []Entity {
	sort.SliceStable(cands, func(i, j int) bool {
		if cands[i].priority != cands[j].priority {
			return cands[i].priority > cands[j].priority
		}
		return (cands[i].End - cands[i].Start) > (cands[j].End - cands[j].Start)
	})
	var out []Entity
	for _, c := range cands {
		overlap := false
		for _, o := range out {
			if c.Start < o.End && o.Start < c.End {
				overlap = true
				break
			}
		}
		if !overlap {
			out = append(out, c.Entity)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Start < out[j].Start })
	return out
}

// Merge combines entities from several detectors (e.g. rules + ML),
// preferring the higher score on overlap.
// strongTypes are validated by structure or checksum. Where one overlaps a
// model span (the model sometimes marks "sanjay.kumar" in
// "sanjay.kumar@okhdfcbank" as a PERSON), the structured match wins. Weak
// context types (AGE, DATE ...) stay below the model, so a model ADDRESS
// containing "3F" is never split.
var strongTypes = map[Type]bool{Email: true, UPI: true, PAN: true, Aadhaar: true, GSTIN: true, Card: true,
	Phone: true, Passport: true, VoterID: true, IFSC: true, Secret: true, UAN: true, DrivingLicense: true,
	VehicleReg: true, BankAccount: true}

func Merge(groups ...[]Entity) []Entity {
	var cands []cand
	for _, g := range groups {
		for _, e := range g {
			p := int(e.Score * 1000)
			if strongTypes[e.Type] {
				p += 1000
			}
			cands = append(cands, cand{e, p})
		}
	}
	return resolve(cands)
}

func isWordByte(b byte) bool {
	return b >= '0' && b <= '9' || b >= 'A' && b <= 'Z' || b >= 'a' && b <= 'z' || b == '_'
}

// boundaryOK rejects matches glued to other letters/digits, e.g. a 12-digit
// run inside a 20-digit number. (Go's regexp has no lookaround.)
func boundaryOK(text string, s, e int) bool {
	if s > 0 && isWordByte(text[s-1]) {
		return false
	}
	if e < len(text) && isWordByte(text[e]) {
		return false
	}
	return true
}

// dottedContinues rejects dotted-number matches inside longer dotted runs,
// e.g. "1.2.3.4" inside the version string "1.2.3.4.5".
func dottedContinues(text string, s, e int) bool {
	isDigit := func(b byte) bool { return b >= '0' && b <= '9' }
	if e+1 < len(text) && text[e] == '.' && isDigit(text[e+1]) {
		return true
	}
	return s >= 2 && text[s-1] == '.' && isDigit(text[s-2])
}

func hasContext(lower string, start int, words []string) bool {
	from := start - contextWindow
	if from < 0 {
		from = 0
	}
	window := lower[from:start]
	for _, w := range words {
		if strings.Contains(window, w) {
			return true
		}
	}
	return false
}

func digitsOnly(s string) string {
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		if s[i] >= '0' && s[i] <= '9' {
			b.WriteByte(s[i])
		}
	}
	return b.String()
}
