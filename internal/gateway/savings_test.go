package gateway

import (
	"fmt"
	"math/rand"
	"net/http"
	"strings"
	"testing"

	"github.com/srujaneenapati/pahara/internal/config"
)

// TestSavingsReport replays a simulated customer-support workload and reports
// what caching and routing save. The workload is synthetic: the numbers show
// the mechanism and its order of magnitude, not a promise for real traffic.
// Your own hit rate depends on how repetitive your traffic is.
//
//	go test ./internal/gateway -run SavingsReport -v
func TestSavingsReport(t *testing.T) {
	if testing.Short() {
		t.Skip()
	}
	const n = 3000
	rng := rand.New(rand.NewSource(7))
	letters := "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
	pan := func() string {
		b := []byte("AAAPA0000A")
		for _, i := range []int{0, 1, 2, 4, 9} {
			b[i] = letters[rng.Intn(26)]
		}
		for i := 5; i < 9; i++ {
			b[i] = byte('0' + rng.Intn(10))
		}
		return string(b)
	}
	phone := func() string { return fmt.Sprintf("%d%09d", 6+rng.Intn(4), rng.Intn(1e9)) }

	faqs := []string{ // no personal data: every cache can reuse these
		"What are your branch timings on Saturday?", "How do I reset my net banking password?",
		"What documents are needed to open a savings account?", "How long does a NEFT transfer take?",
		"What is the minimum balance for a savings account?", "How do I download my account statement?",
		"How do I add a nominee to my account?", "Can I close my fixed deposit before maturity?",
		"How do I activate UPI on my account?", "What is the late payment fee on my credit card?",
		"How do I get a duplicate passbook?", "What is the interest rate on a home loan?",
		"How do I block my debit card?", "How can I generate my debit card PIN?",
		"Compare the regular and tax-saver fixed deposits step by step and explain the trade-offs.",
		"Analyze whether prepaying my home loan or investing in a fixed deposit is better, with the pros and cons.",
	}
	personal := []func() string{ // same question, a different customer's data each time
		func() string { return "Is PAN " + pan() + " linked to my account?" },
		func() string { return "Phone " + phone() + ": when will my new card arrive?" },
		func() string { return "Please update my KYC, PAN " + pan() + ", mobile " + phone() + "." },
		func() string { return "My registered number is " + phone() + ". How do I enable SMS alerts?" },
	}
	unique := func() string { // one-off questions: nothing can be reused
		return fmt.Sprintf("On %d-%02d I was charged Rs %d twice at merchant %d; the reference is %d. What should I do?",
			2026, 1+rng.Intn(12), 100+rng.Intn(9000), rng.Intn(1e6), rng.Intn(1e9))
	}
	zipf := rand.NewZipf(rng, 1.2, 1, uint64(len(faqs)-1))

	var reqs []string
	for i := 0; i < n; i++ {
		switch r := rng.Float64(); {
		case r < 0.55:
			reqs = append(reqs, faqs[zipf.Uint64()])
		case r < 0.85:
			reqs = append(reqs, personal[rng.Intn(len(personal))]())
		default:
			reqs = append(reqs, unique())
		}
	}

	setup := func(cacheOn bool) *env {
		return newEnv(t, func(c *config.Config) {
			c.Cache = config.CacheConfig{Enabled: cacheOn, MaxEntries: 100000}
			// roughly "mini" vs "frontier" list prices, $ per million tokens
			c.Models[0].InputPerMTok, c.Models[0].OutputPerMTok = 0.15, 0.60
			c.Models[1].InputPerMTok, c.Models[1].OutputPerMTok = 3, 15
			c.Routes = []config.RouteConfig{{Name: "auto", Cheap: "gpt-test", Strong: "claude-test"}}
		})
	}
	type result struct {
		calls         int
		cost, saved   float64
		cheap, strong int
	}
	run := func(e *env, model string) result {
		for _, q := range reqs {
			resp, body := e.post("pk-support", det(model, q, false))
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("%d %s", resp.StatusCode, body)
			}
		}
		st, err := e.ledger.Stats(1)
		if err != nil {
			t.Fatal(err)
		}
		r := result{calls: e.oa.calls() + e.an.calls(), cost: st.Totals.CostUSD, saved: st.Totals.SavedUSD}
		for _, m := range st.ByModel {
			switch m.Key {
			case "gpt-test":
				r.cheap = m.Requests
			case "claude-test":
				r.strong = m.Requests
			}
		}
		return r
	}

	base := run(setup(false), "claude-test")     // everything on the strong model, no cache
	cacheOnly := run(setup(true), "claude-test") // Pahara cache, strong model
	routeOnly := run(setup(false), "auto")       // routing, no cache
	both := run(setup(true), "auto")             // routing + cache

	seen := map[string]bool{} // a cache keyed on the raw text
	rawHits := 0
	for _, q := range reqs {
		if seen[q] {
			rawHits++
		}
		seen[q] = true
	}

	pct := func(x float64) string { return fmt.Sprintf("%5.1f%%", 100*x) }
	var b strings.Builder
	fmt.Fprintf(&b, "\nSimulated support workload: %d requests (55%% FAQ, 30%% same question with the customer's own PAN/phone, 15%% one-off)\n\n", n)
	fmt.Fprintf(&b, "Cache hit rate, plain cache keyed on raw text: %s\n", pct(float64(rawHits)/n))
	fmt.Fprintf(&b, "Cache hit rate, Pahara (keyed on redacted text): %s\n\n", pct(1-float64(cacheOnly.calls)/n))
	fmt.Fprintf(&b, "%-34s %10s %12s %10s\n", "setup", "LLM calls", "cost (USD)", "vs base")
	for _, row := range []struct {
		name string
		r    result
	}{{"strong model only (baseline)", base}, {"+ Pahara cache", cacheOnly}, {"auto routing", routeOnly}, {"auto routing + cache", both}} {
		fmt.Fprintf(&b, "%-34s %10d %12.4f %10s\n", row.name, row.r.calls, row.r.cost, pct(row.r.cost/base.cost-1))
	}
	fmt.Fprintf(&b, "\nauto routing sent %d requests to the cheap model and %d to the strong one\n", routeOnly.cheap, routeOnly.strong)
	t.Log(b.String())

	if cacheOnly.calls >= base.calls || both.cost >= base.cost {
		t.Fatal("caching and routing should reduce calls and cost")
	}
	if float64(rawHits)/n >= 1-float64(cacheOnly.calls)/n {
		t.Fatal("redaction-aware cache should beat a raw-text cache on this workload")
	}
}
