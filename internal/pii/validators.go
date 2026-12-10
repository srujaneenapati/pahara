package pii

import "strings"

// ---- Aadhaar: 12 digits, first digit 2-9, Verhoeff check digit ----

var verhoeffD = [10][10]int{
	{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 2, 3, 4, 0, 6, 7, 8, 9, 5},
	{2, 3, 4, 0, 1, 7, 8, 9, 5, 6}, {3, 4, 0, 1, 2, 8, 9, 5, 6, 7},
	{4, 0, 1, 2, 3, 9, 5, 6, 7, 8}, {5, 9, 8, 7, 6, 0, 4, 3, 2, 1},
	{6, 5, 9, 8, 7, 1, 0, 4, 3, 2}, {7, 6, 5, 9, 8, 2, 1, 0, 4, 3},
	{8, 7, 6, 5, 9, 3, 2, 1, 0, 4}, {9, 8, 7, 6, 5, 4, 3, 2, 1, 0},
}

var verhoeffP = [8][10]int{
	{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 5, 7, 6, 2, 8, 3, 0, 9, 4},
	{5, 8, 0, 3, 7, 9, 6, 1, 4, 2}, {8, 9, 1, 6, 0, 4, 3, 5, 2, 7},
	{9, 4, 5, 3, 1, 2, 6, 8, 7, 0}, {4, 2, 8, 6, 5, 7, 3, 9, 0, 1},
	{2, 7, 9, 3, 8, 0, 6, 4, 1, 5}, {7, 0, 4, 6, 9, 1, 3, 2, 5, 8},
}

var verhoeffInv = [10]int{0, 4, 3, 2, 1, 5, 6, 7, 8, 9}

// VerhoeffValid reports whether the digit string (check digit last) is valid.
func VerhoeffValid(num string) bool {
	c := 0
	n := len(num)
	for i := 0; i < n; i++ {
		d := int(num[n-1-i] - '0')
		if d < 0 || d > 9 {
			return false
		}
		c = verhoeffD[c][verhoeffP[i%8][d]]
	}
	return c == 0
}

// VerhoeffCheckDigit computes the check digit to append to num.
func VerhoeffCheckDigit(num string) byte {
	c := 0
	n := len(num)
	for i := 0; i < n; i++ {
		d := int(num[n-1-i] - '0')
		c = verhoeffD[c][verhoeffP[(i+1)%8][d]]
	}
	return byte('0' + verhoeffInv[c])
}

func validAadhaar(m string) bool {
	d := digitsOnly(m)
	if len(d) != 12 || d[0] < '2' {
		return false
	}
	// Separators must be consistent: "1234 5678 9012" or "123456789012".
	if strings.ContainsAny(m, " -") && len(m) != 14 {
		return false
	}
	return VerhoeffValid(d)
}

// ---- GSTIN: 15 chars, state code, embedded PAN, base-36 check char ----

const gstChars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

// GSTINCheckChar computes the 15th character from the first 14.
func GSTINCheckChar(first14 string) byte {
	sum := 0
	for i := 0; i < 14; i++ {
		v := strings.IndexByte(gstChars, first14[i])
		factor := 1
		if i%2 == 1 {
			factor = 2
		}
		p := v * factor
		sum += p/36 + p%36
	}
	return gstChars[(36-sum%36)%36]
}

func validGSTIN(m string) bool {
	if len(m) != 15 {
		return false
	}
	state := int(m[0]-'0')*10 + int(m[1]-'0')
	if !(state >= 1 && state <= 38 || state == 97 || state == 99) {
		return false
	}
	return GSTINCheckChar(m[:14]) == m[14]
}

// ---- Payment cards: Luhn ----

func luhnValid(d string) bool {
	sum, alt := 0, false
	for i := len(d) - 1; i >= 0; i-- {
		n := int(d[i] - '0')
		if alt {
			n *= 2
			if n > 9 {
				n -= 9
			}
		}
		sum += n
		alt = !alt
	}
	return sum%10 == 0
}

func validCard(m string) bool {
	d := digitsOnly(m)
	if len(d) < 13 || len(d) > 19 {
		return false
	}
	// Known issuer prefixes: Visa 4, Mastercard 51-55/22-27, Amex 34/37,
	// RuPay 60/65/81/82/508, Discover 6011/65, Diners 36/38, JCB 35.
	p2 := d[:2]
	switch {
	case d[0] == '4':
	case p2 >= "51" && p2 <= "55", p2 >= "22" && p2 <= "27":
	case p2 == "34", p2 == "37", p2 == "35", p2 == "36", p2 == "38":
	case p2 == "60", p2 == "65", p2 == "81", p2 == "82", strings.HasPrefix(d, "508"):
	default:
		return false
	}
	return luhnValid(d)
}

// ---- UPI: handle@psp where psp has no dot (otherwise it's an email) ----

var knownPSP = map[string]bool{
	"ybl": true, "ibl": true, "axl": true, "okaxis": true, "okhdfcbank": true, "okicici": true, "oksbi": true,
	"paytm": true, "ptyes": true, "ptaxis": true, "pthdfc": true, "ptsbi": true, "upi": true, "apl": true,
	"yapl": true, "axisbank": true, "icici": true, "hdfcbank": true, "sbi": true, "kotak": true, "fbl": true,
	"barodampay": true, "idfcfirst": true, "jupiteraxis": true, "freecharge": true, "airtel": true, "jio": true,
	"waaxis": true, "wahdfcbank": true, "waicici": true, "wasbi": true, "pingpay": true, "slc": true, "superyes": true,
}

func validUPI(m string) bool {
	at := strings.LastIndexByte(m, '@')
	psp := strings.ToLower(m[at+1:])
	// Unknown handles are accepted too (new PSPs appear often), but the
	// regex already guarantees no dot, so "x@gmail.com" never matches here.
	_ = knownPSP[psp]
	return at >= 2
}

// ---- Indian mobile numbers: 10 digits starting 6-9, optional +91/0 ----

func validPhone(m string) bool {
	d := digitsOnly(m)
	switch len(d) {
	case 10:
		return d[0] >= '6'
	case 11:
		return d[0] == '0' && d[1] >= '6'
	case 12:
		return strings.HasPrefix(d, "91") && d[2] >= '6'
	}
	return false
}
