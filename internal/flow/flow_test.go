package flow

import (
	"regexp"
	"strings"
	"testing"

	"github.com/srujaneenapati/pahara/internal/pii"
)

func vaultWith(t *testing.T, text string) (*pii.Vault, string) {
	v := pii.NewVault()
	red, err := pii.NewRedactor(pii.Policy{Default: pii.ActionRedact}).Redact(text, v)
	if err != nil {
		t.Fatal(err)
	}
	return v, red
}

func TestWithholdOutsideDomain(t *testing.T) {
	v, red := vaultWith(t, "aadhaar 9429 4397 3591, email ravi@gmail.com, boss asha@sahyadribank.com")
	aad := regexp.MustCompile(`\[\[AADHAAR_\d\]\]`).FindString(red)
	emails := regexp.MustCompile(`\[\[EMAIL_\d\]\]`).FindAllString(red, -1)
	p := Policy{Rules: []Rule{{Tools: []string{"*_email"}, Deny: []pii.Type{pii.Aadhaar},
		UnlessArg: "to", UnlessRe: regexp.MustCompile(`@sahyadribank\.com$`), Action: Withhold}}}

	out, dec, blocked := p.Apply("send_email", `{"to":"`+emails[0]+`","body":"Aadhaar `+aad+`"}`, v)
	if blocked || len(dec) != 1 || !strings.Contains(out, aad) || strings.Contains(out, "9429") || !strings.Contains(out, "ravi@gmail.com") {
		t.Fatalf("outside recipient: aadhaar must stay a placeholder, email restored: %s %+v", out, dec)
	}
	out, dec, _ = p.Apply("send_email", `{"to":"`+emails[1]+`","body":"Aadhaar `+aad+`"}`, v)
	if len(dec) != 0 || !strings.Contains(out, "9429 4397 3591") {
		t.Fatalf("internal recipient may receive it: %s %+v", out, dec)
	}
	out, dec, _ = p.Apply("lookup_customer", `{"aadhaar":"`+aad+`"}`, v)
	if len(dec) != 0 || !strings.Contains(out, "9429 4397 3591") {
		t.Fatalf("other tools are not affected: %s", out)
	}
	// one outside recipient among several is enough to withhold
	out, dec, _ = p.Apply("send_email", `{"to":["`+emails[1]+`","`+emails[0]+`"],"body":"`+aad+`"}`, v)
	if len(dec) != 1 || strings.Contains(out, "9429") {
		t.Fatalf("mixed recipients must withhold: %s", out)
	}
}

func TestBlockAndAll(t *testing.T) {
	v, red := vaultWith(t, "PAN ABCPE1234F")
	p := Policy{Rules: []Rule{{Tools: []string{"post_to_slack"}, All: true, Action: Block}}}
	_, dec, blocked := p.Apply("post_to_slack", `{"text":"`+red+`"}`, v)
	if !blocked || len(dec) != 1 || dec[0].Types[0] != pii.PAN {
		t.Fatalf("block: %+v", dec)
	}
}
