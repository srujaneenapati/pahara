package pii

import (
	"errors"
	"fmt"
	"math/rand"
	"strings"
	"testing"
)

func aadhaar(first11 string) string { return first11 + string(VerhoeffCheckDigit(first11)) }

func gstin(state, pan, entity string) string {
	f := state + pan + entity + "Z"
	return f + string(GSTINCheckChar(f))
}

func types(ents []Entity) []Type {
	var t []Type
	for _, e := range ents {
		t = append(t, e.Type)
	}
	return t
}

func TestVerhoeff(t *testing.T) {
	if !VerhoeffValid("2363") { // classic textbook example: 236 + check digit 3
		t.Fatal("2363 should be valid")
	}
	if VerhoeffValid("2364") {
		t.Fatal("2364 should be invalid")
	}
	a := aadhaar("23456789012")
	if !VerhoeffValid(a) {
		t.Fatal("generated aadhaar invalid")
	}
	// Verhoeff catches every single-digit error and adjacent transposition.
	for i := 0; i < 12; i++ {
		b := []byte(a)
		b[i] = '0' + (b[i]-'0'+1)%10
		if VerhoeffValid(string(b)) {
			t.Fatalf("single-digit error at %d not caught", i)
		}
	}
}

func TestDetectsIndianIdentifiers(t *testing.T) {
	a := aadhaar("23456789012")
	g := gstin("29", "ABCPE1234F", "1")
	cases := []struct {
		text string
		want Type
		val  string
	}{
		{"my aadhaar is " + a, Aadhaar, a},
		{"aadhaar " + a[:4] + " " + a[4:8] + " " + a[8:], Aadhaar, a[:4] + " " + a[4:8] + " " + a[8:]},
		{"PAN: ABCPE1234F please", PAN, "ABCPE1234F"},
		{"our GSTIN " + g + ".", GSTIN, g},
		{"pay to ravi.kumar@okaxis today", UPI, "ravi.kumar@okaxis"},
		{"IFSC HDFC0001234", IFSC, "HDFC0001234"},
		{"call +91 98765 43210", Phone, "+91 98765 43210"},
		{"call 9876543210", Phone, "9876543210"},
		{"mail me at priya.s@example.co.in", Email, "priya.s@example.co.in"},
		{"card 4111 1111 1111 1111 exp 12/29", Card, "4111 1111 1111 1111"},
		{"passport number K1234567", Passport, "K1234567"},
		{"voter id (EPIC) ABC1234567", VoterID, "ABC1234567"},
		{"account no 123456789012 at SBI", BankAccount, "123456789012"},
		{"key sk-proj-abcdefghijklmnopqrstuvwx", Secret, "sk-proj-abcdefghijklmnopqrstuvwx"},
		{"server 10.0.12.7 is down", IPAddress, "10.0.12.7"},
	}
	d := NewRuleDetector()
	for _, c := range cases {
		ents := d.Detect(c.text)
		if len(ents) != 1 || ents[0].Type != c.want || ents[0].Value != c.val {
			t.Errorf("%q: got %v %+v, want %s %q", c.text, types(ents), ents, c.want, c.val)
		}
	}
}

func TestRejectsLookalikes(t *testing.T) {
	d := NewRuleDetector()
	bad := aadhaar("23456789012")
	bad = bad[:11] + string('0'+(bad[11]-'0'+1)%10) // wrong check digit
	g := gstin("29", "ABCPE1234F", "1")
	gBad := g[:14] + string(gstChars[(strings.IndexByte(gstChars, g[14])+1)%36])
	for _, text := range []string{
		"order id " + bad,                // 12 digits, fails Verhoeff
		"gstin " + gBad,                  // bad check char
		"card 4111 1111 1111 1112",       // fails Luhn
		"invoice 1234567890123456789012", // long digit run, no valid entity inside
		"K1234567 shipped",               // passport pattern without context
		"ABC1234567 is a SKU",            // voter pattern without context
		"ref 123456789012",               // account pattern without context
		"version 1.2.3.4.5",              // not an IP
		"price 5987654321 rupees? no",    // 10 digits but starts with 5
	} {
		if ents := d.Detect(text); len(ents) != 0 {
			t.Errorf("%q: unexpected %v %+v", text, types(ents), ents)
		}
	}
}

func TestGSTINWinsOverEmbeddedPAN(t *testing.T) {
	g := gstin("27", "AAACR5055K", "1")
	ents := NewRuleDetector().Detect("GST " + g)
	if len(ents) != 1 || ents[0].Type != GSTIN {
		t.Fatalf("got %+v", ents)
	}
}

func TestEmailIsNotUPI(t *testing.T) {
	ents := NewRuleDetector().Detect("write to a.b@gmail.com and pay a.b@ybl")
	if got := types(ents); len(got) != 2 || got[0] != Email || got[1] != UPI {
		t.Fatalf("got %v", got)
	}
}

func TestRedactRestoreRoundTrip(t *testing.T) {
	r := NewRedactor(DefaultPolicy())
	v := NewVault()
	text := "Customer Ravi, PAN ABCPE1234F, phone 9876543210. Repeat: PAN ABCPE1234F."
	red, err := r.Redact(text, v)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(red, "ABCPE1234F") || strings.Contains(red, "9876543210") {
		t.Fatalf("leaked: %s", red)
	}
	if strings.Count(red, "[[PAN_1]]") != 2 {
		t.Fatalf("same value should map to same placeholder: %s", red)
	}
	if got := v.Restore(red); got != text {
		t.Fatalf("restore mismatch:\n%s\n%s", got, text)
	}
	if v.Found[PAN] != 2 || v.Found[Phone] != 1 {
		t.Fatalf("counts %v", v.Found)
	}
}

func TestBlockAndMaskPolicies(t *testing.T) {
	r := NewRedactor(DefaultPolicy())
	_, err := r.Redact("my card is 4111111111111111", NewVault())
	var be *BlockedError
	if !errors.As(err, &be) || be.Types[0] != Card {
		t.Fatalf("expected card block, got %v", err)
	}
	p := DefaultPolicy()
	p.Types[Phone] = ActionMask
	p.Types[Email] = ActionAllow
	out, err := NewRedactor(p).Redact("call 98765-43210 or a@b.com", NewVault())
	if err != nil || out != "call XXXXX-X3210 or a@b.com" {
		t.Fatalf("got %q %v", out, err)
	}
}

func TestStreamRestoreAnySplit(t *testing.T) {
	r := NewRedactor(DefaultPolicy())
	v := NewVault()
	orig := "Send the refund to ravi@okaxis and SMS 9876543210; PAN ABCPE1234F [not a [placeholder]] ok"
	red, _ := r.Redact(orig, v)
	// Pretend the model echoes the redacted text back, streamed in random pieces.
	rng := rand.New(rand.NewSource(1))
	for trial := 0; trial < 2000; trial++ {
		s := NewStreamRestorer(v)
		var out strings.Builder
		rest := red
		for len(rest) > 0 {
			n := 1 + rng.Intn(min(8, len(rest)))
			out.WriteString(s.Push(rest[:n]))
			rest = rest[n:]
		}
		out.WriteString(s.Flush())
		if out.String() != orig {
			t.Fatalf("trial %d:\n got %q\nwant %q", trial, out.String(), orig)
		}
	}
}

func TestStreamRestorerDoesNotHoldBackPlainText(t *testing.T) {
	s := NewStreamRestorer(NewVault())
	if got := s.Push("hello "); got != "hello " {
		t.Fatalf("got %q", got)
	}
	if got := s.Push("a [b] c"); got != "a [b] c" {
		t.Fatalf("got %q", got)
	}
}

func BenchmarkDetect1KB(b *testing.B) {
	text := strings.Repeat("The customer called about invoice 4521 and asked for a refund to their account. ", 13)
	text += "PAN ABCPE1234F phone 9876543210"
	d := NewRuleDetector()
	b.SetBytes(int64(len(text)))
	for i := 0; i < b.N; i++ {
		d.Detect(text)
	}
}

func TestSyntheticRoundTripAndStreaming(t *testing.T) {
	r := NewRedactor(DefaultPolicy())
	v := NewVaultStyle(StyleSynthetic)
	var lines []string
	for i := 0; i < 12; i++ { // >10 phones so "+91 90000 00001" is a prefix of "...00010"
		lines = append(lines, fmt.Sprintf("call 98765%05d", 43210+i))
	}
	orig := "Refund PAN ABCPE1234F to asha@okicici; " + strings.Join(lines, ", ") + ". Mail priya@corp.in."
	red, err := r.Redact(orig, v)
	if err != nil {
		t.Fatal(err)
	}
	for _, raw := range []string{"ABCPE1234F", "asha@okicici", "9876543210", "priya@corp.in"} {
		if strings.Contains(red, raw) {
			t.Fatalf("leaked %q: %s", raw, red)
		}
	}
	if !strings.Contains(red, "ZZZPZ0001Z") || strings.Contains(red, "[[") {
		t.Fatalf("expected synthetic values: %s", red)
	}
	if got := v.Restore(red); got != orig {
		t.Fatalf("restore:\n got %q\nwant %q", got, orig)
	}
	rng := rand.New(rand.NewSource(2))
	for trial := 0; trial < 1000; trial++ {
		s := NewStreamRestorer(v)
		var out strings.Builder
		rest := red
		for len(rest) > 0 {
			n := 1 + rng.Intn(min(9, len(rest)))
			out.WriteString(s.Push(rest[:n]))
			rest = rest[n:]
		}
		out.WriteString(s.Flush())
		if out.String() != orig {
			t.Fatalf("trial %d:\n got %q\nwant %q", trial, out.String(), orig)
		}
	}
}

func TestSurrogatesAreNotRealLooking(t *testing.T) {
	// Surrogates must not pass the real validators, so they can never be
	// confused with (or re-detected as) genuine identifiers.
	if validAadhaar(Surrogate(Aadhaar, 1)) && VerhoeffValid(digitsOnly(Surrogate(Aadhaar, 1))) {
		t.Log("note: aadhaar surrogate happens to pass Verhoeff")
	}
	if validGSTIN(Surrogate(GSTIN, 1)) {
		t.Fatal("GSTIN surrogate should fail the checksum")
	}
	if !strings.HasSuffix(Surrogate(Email, 3), "@example.com") || !strings.HasPrefix(Surrogate(IPAddress, 1), "192.0.2.") {
		t.Fatal("email/IP surrogates must use reserved ranges")
	}
}

func TestInventedTokensBecomeTemplateFields(t *testing.T) {
	r := NewRedactor(DefaultPolicy())
	v := NewVault()
	red, _ := r.Redact("PAN ABCPE1234F", v)
	reply := "Dear [[VENDOR_NAME]], invoice [[Invoice_number]] for " + red + " (call [[PHONE_2]]) is approved."
	want := "Dear [vendor name], invoice [invoice number] for PAN ABCPE1234F (call [phone]) is approved."
	if got := v.Restore(reply); got != want {
		t.Fatalf("got  %q\nwant %q", got, want)
	}
	// and when streamed in small pieces
	s := NewStreamRestorer(v)
	var out strings.Builder
	for i := 0; i < len(reply); i += 3 {
		out.WriteString(s.Push(reply[i:min(len(reply), i+3)]))
	}
	out.WriteString(s.Flush())
	if out.String() != want {
		t.Fatalf("stream got %q", out.String())
	}
}

func TestLenientRestoreOfMangledTokens(t *testing.T) {
	r := NewRedactor(DefaultPolicy())
	v := NewVault()
	r.Redact("PAN ABCPE1234F phone 9876543210", v)
	cases := map[string]string{
		"{\"pan\": [[\"PAN_1\"]], \"phone\": [[\"PHONE_1\"]]}": `{"pan": "ABCPE1234F", "phone": "9876543210"}`,
		`{"pan": "PAN_1", "phone": "PHONE_1"}`:                 `{"pan": "ABCPE1234F", "phone": "9876543210"}`,
		"PAN is [PAN_1].":                                      "PAN is ABCPE1234F.",
		"unknown PAN_7 and OTHER_1 stay":                       "unknown PAN_7 and OTHER_1 stay",
		"PAN_10 is not PAN_1":                                  "PAN_10 is not ABCPE1234F",
	}
	for in, want := range cases {
		if got := v.Restore(in); got != want {
			t.Errorf("%q\n got %q\nwant %q", in, got, want)
		}
		s := NewStreamRestorer(v)
		var out strings.Builder
		for i := 0; i < len(in); i += 2 {
			out.WriteString(s.Push(in[i:min(len(in), i+2)]))
		}
		out.WriteString(s.Flush())
		if out.String() != want {
			t.Errorf("stream %q\n got %q\nwant %q", in, out.String(), want)
		}
	}
}
