package pii

import "testing"

func TestContextDetectors(t *testing.T) {
	d := NewRuleDetector()
	find := func(text string, typ Type) string {
		for _, e := range d.Detect(text) {
			if e.Type == typ {
				return text[e.Start:e.End]
			}
		}
		return ""
	}
	pos := []struct {
		text string
		typ  Type
		want string
	}{
		{"pan no. abcpe1234f pls update", PAN, "abcpe1234f"},
		{"My PAN is Abcpe1234F", PAN, "Abcpe1234F"},
		{"a/c no 5010 0234 5678 90 frozen", BankAccount, "5010 0234 5678 90"},
		{"DOB: 14/08/1987, blood group B+", DOB, "14/08/1987"},
		{"date of birth 3rd March 1990", DOB, "3rd March 1990"},
		{"Patient ID: PT-20931 admitted", PatientID, "PT-20931"},
		{"UHID 88213045 ward 4", PatientID, "88213045"},
		{"policy no. 2345-6789-01 lapsed", PolicyNumber, "2345-6789-01"},
		{"emp id E10234 joined Monday", EmployeeID, "E10234"},
		{"customer id CUST99812 has a complaint", CustomerID, "CUST99812"},
		{"UAN 100912345678 for PF transfer", UAN, "100912345678"},
		{"DL no MH12 20110012345 expired", DrivingLicense, "MH12 20110012345"},
		{"car MH 12 AB 1234 parked outside", VehicleReg, "MH 12 AB 1234"},
		{"vehicle ka01mj2023 towed", VehicleReg, "ka01mj2023"},
		{"Patient, age 54, chest pain", Age, "54"},
		{"Rakesh, 45/M, fever since 3 days", Age, "45"},
		// from the whole-system development set
		{"My employee ID is EMP-2024-0091. Please update", EmployeeID, "EMP-2024-0091"},
		{"my date of birth is 17/02/1997. Please correct", DOB, "17/02/1997"},
		{"My insurance policy number is HLT-9081726. Please share", PolicyNumber, "HLT-9081726"},
		{"My patient ID is 881920. I have been", PatientID, "881920"},
		{"Joining date 12-08-2022.", Date, "12-08-2022"},
		{"Next appointment on 19/12/2026.", Date, "19/12/2026"},
		{"follow-up on 3 March 2026 at noon", Date, "3 March 2026"},
	}
	for _, c := range pos {
		if got := find(c.text, c.typ); got != c.want {
			t.Errorf("%q: %s = %q, want %q (all: %+v)", c.text, c.typ, got, c.want, d.Detect(c.text))
		}
	}
	neg := []struct {
		text string
		typ  Type
	}{
		{"use coupon abcde1234x at checkout", PAN}, // 4th letter D is not a PAN holder type
		{"the policy covers dental treatment", PolicyNumber},
		{"our customer service team is available", CustomerID},
		{"register at the hospital reception", PatientID},
		{"born in 1987 in Pune", DOB},
		{"order 4471 shipped", BankAccount},
		{"Room 12 is on the left", Age},
		{"version v2.1 released", VehicleReg},
		{"BP 160/100, sugar 245 mg/dL", Date},
		{"Room capacity is 12 people", Date},
		{"dated 31/13/2026", Date}, // month 13
	}
	for _, c := range neg {
		if got := find(c.text, c.typ); got != "" {
			t.Errorf("%q: false %s %q", c.text, c.typ, got)
		}
	}
	// a checksum-valid 12-digit number after "a/c" is an account, not Aadhaar
	num := "23412341234"
	num += string(VerhoeffCheckDigit(num))
	if !validAadhaar(num) {
		t.Fatal("test number should be checksum-valid")
	}
	if find("a/c "+num+" debited", Aadhaar) != "" || find("a/c "+num+" debited", BankAccount) != num {
		t.Errorf("account number taken for Aadhaar: %+v", d.Detect("a/c "+num+" debited"))
	}
	if got := find("Transaction ID "+num+". Refund not received", Aadhaar); got != "" {
		t.Errorf("a transaction reference taken for Aadhaar: %q", got)
	}
	if find("aadhaar "+num, Aadhaar) != num {
		t.Errorf("with the word aadhaar it is an Aadhaar: %+v", d.Detect("aadhaar "+num))
	}
}

func TestStructuredBeatsModelSpan(t *testing.T) {
	text := "My UPI is sanjay.kumar@okhdfcbank today"
	rules := NewRuleDetector().Detect(text)
	model := []Entity{{Type: Person, Start: 10, End: 22, Score: 0.97}} // "sanjay.kumar"
	got := Merge(rules, model)
	if len(got) != 1 || got[0].Type != UPI || text[got[0].Start:got[0].End] != "sanjay.kumar@okhdfcbank" {
		t.Fatalf("the UPI match should win over the overlapping model span: %+v", got)
	}
	// a weak type does not split a model address
	addr := "Deliver to Flat 3F, MG Road, Pune"
	model = []Entity{{Type: Address, Start: 11, End: len(addr), Score: 0.9}}
	got = Merge(NewRuleDetector().Detect(addr), model)
	if len(got) != 1 || got[0].Type != Address {
		t.Fatalf("the model address should stay whole: %+v", got)
	}
}
