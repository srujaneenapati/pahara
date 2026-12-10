package pii

import (
	"fmt"
	"math/rand"
	"strings"
)

// Fake identifiers that pass the same checks the detector applies, for
// writing test sets (`pahara fake-ids`). People inventing an Aadhaar number by
// hand get a valid checksum only 1 time in 10, and the detector rightly ignores
// invalid ones, so a hand-written test set needs these.

const upper = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

func digits(r *rand.Rand, n int) string {
	var b strings.Builder
	for i := 0; i < n; i++ {
		b.WriteByte(byte('0' + r.Intn(10)))
	}
	return b.String()
}

func letters(r *rand.Rand, n int) string {
	var b strings.Builder
	for i := 0; i < n; i++ {
		b.WriteByte(upper[r.Intn(26)])
	}
	return b.String()
}

func FakeAadhaar(r *rand.Rand) string {
	d := fmt.Sprint(2+r.Intn(8)) + digits(r, 10)
	d += string(VerhoeffCheckDigit(d))
	return d[:4] + " " + d[4:8] + " " + d[8:]
}

func FakePAN(r *rand.Rand) string {
	// 4th letter: P individual, C company, H HUF, F firm ...
	return letters(r, 3) + string("PPPPCHF"[r.Intn(7)]) + letters(r, 1) + digits(r, 4) + letters(r, 1)
}

func FakeGSTIN(r *rand.Rand) string {
	state := fmt.Sprintf("%02d", 1+r.Intn(37))
	first14 := state + FakePAN(r) + fmt.Sprint(1+r.Intn(9)) + "Z"
	return first14 + string(GSTINCheckChar(first14))
}

func FakeCard(r *rand.Rand) string {
	prefix := []string{"4", "52", "53", "60", "65"}[r.Intn(5)]
	body := prefix + digits(r, 15-len(prefix))
	// Luhn check digit
	sum, alt := 0, true
	for i := len(body) - 1; i >= 0; i-- {
		n := int(body[i] - '0')
		if alt {
			n *= 2
			if n > 9 {
				n -= 9
			}
		}
		sum += n
		alt = !alt
	}
	d := body + fmt.Sprint((10-sum%10)%10)
	return d[:4] + " " + d[4:8] + " " + d[8:12] + " " + d[12:]
}

func FakePhone(r *rand.Rand) string {
	return fmt.Sprint(6+r.Intn(4)) + digits(r, 9)
}

func FakeIFSC(r *rand.Rand) string {
	return []string{"SBIN", "HDFC", "ICIC", "UTIB", "KKBK", "PUNB", "CNRB"}[r.Intn(7)] + "0" + digits(r, 6)
}
