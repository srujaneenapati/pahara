package pii

import (
	"math/rand"
	"testing"
)

func TestFakeIDsAreDetected(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	d := NewRuleDetector()
	for i := 0; i < 200; i++ {
		for typ, v := range map[Type]string{Aadhaar: FakeAadhaar(r), PAN: FakePAN(r), GSTIN: FakeGSTIN(r),
			Card: FakeCard(r), Phone: FakePhone(r), IFSC: FakeIFSC(r)} {
			text := "Details: " + v + " thanks"
			found := false
			for _, e := range d.Detect(text) {
				if e.Type == typ && text[e.Start:e.End] == v {
					found = true
				}
			}
			if !found {
				t.Fatalf("fake %s %q not detected: %+v", typ, v, d.Detect(text))
			}
		}
	}
}
