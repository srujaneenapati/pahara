package cache

import (
	"regexp"
	"sort"
	"strings"
)

// Embeddings rate "Is the branch open on Saturday?" and "...on Sunday?" as
// near-identical (0.96 cosine with multilingual MiniLM, higher than most
// real paraphrases). So before similarity is even considered, two questions
// must mention the same members of each group of mutually exclusive terms.
// Mirrors GROUPS in ml/eval_semantic.py. Add your domain's terms here.
var keywordGroups = []string{
	"monday tuesday wednesday thursday friday saturday sunday weekday weekend holiday",
	"january february march april may june july august september october november december",
	"open close", "activate deactivate enable disable", "increase decrease raise reduce lower",
	"add remove delete", "start stop pause resume cancel", "block unblock", "link unlink delink",
	"before after", "approved rejected declined pending", "credit debit prepaid forex",
	"neft rtgs imps upi cheque swift", "home car personal gold education business vehicle two-wheeler",
	"fixed recurring fd rd savings current salary", "aadhaar pan passport voter",
	"email postal address phone mobile", "late annual joining renewal foreclosure processing",
	"password pin mpin otp", "refund replacement exchange return", "domestic international",
	"net mobile", "renew withdraw prepay",
}

var (
	groupOf = func() map[string]int {
		m := map[string]int{}
		for i, g := range keywordGroups {
			for _, w := range strings.Fields(g) {
				m[w] = i
			}
		}
		return m
	}()
	wordRe = regexp.MustCompile(`[a-z][a-z-]*`)
)

// Keywords returns a canonical string of the contrast terms in a question.
func Keywords(q string) string {
	found := map[int]map[string]bool{}
	for _, w := range wordRe.FindAllString(strings.ToLower(q), -1) {
		if g, ok := groupOf[w]; ok {
			if found[g] == nil {
				found[g] = map[string]bool{}
			}
			found[g][w] = true
		}
	}
	groups := make([]int, 0, len(found))
	for g := range found {
		groups = append(groups, g)
	}
	sort.Ints(groups)
	var parts []string
	for _, g := range groups {
		ws := make([]string, 0, len(found[g]))
		for w := range found[g] {
			ws = append(ws, w)
		}
		sort.Strings(ws)
		parts = append(parts, strings.Join(ws, ","))
	}
	return strings.Join(parts, ";")
}
