package gateway

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/srujaneenapati/pahara/internal/audit"
	"github.com/srujaneenapati/pahara/internal/config"
	"github.com/srujaneenapati/pahara/internal/usage"
)

func adminGet(t *testing.T, e *env, path string) map[string]any {
	req, _ := http.NewRequest("GET", e.gw.URL+path, nil)
	req.Header.Set("Authorization", "Bearer admin-secret")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var out map[string]any
	json.NewDecoder(resp.Body).Decode(&out)
	return out
}

func adminLookup(t *testing.T, e *env, typ, value string) map[string]any {
	req, _ := http.NewRequest("POST", e.gw.URL+"/admin/lookup", strings.NewReader(`{"type":"`+typ+`","value":"`+value+`"}`))
	req.Header.Set("Authorization", "Bearer admin-secret")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var out map[string]any
	json.NewDecoder(resp.Body).Decode(&out)
	return out
}

func TestDataPrincipalLookup(t *testing.T) {
	t.Setenv("TEST_LOOKUP_KEY", "a-long-enough-secret-key")
	e := newEnv(t, func(c *config.Config) { c.Compliance.LookupKeyEnv = "TEST_LOOKUP_KEY" })
	e.post("pk-support", chatBody("gpt-test", "PAN ABCPE1234F, refund please", false))
	e.post("pk-support", chatBody("gpt-test", "my pan abcpe1234f again", false))
	e.post("pk-support", chatBody("gpt-test", "PAN BNZPM2501K", false))
	var out map[string]any
	for i := 0; i < 100; i++ { // fingerprints are written just after the reply
		out = adminLookup(t, e, "PAN", "ABCPE 1234 F")
		if out["count"] == float64(2) {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if out["count"] != float64(2) {
		t.Fatalf("both requests with this PAN (any case/spacing) should be found: %v", out)
	}
	if adminLookup(t, e, "PAN", "XYZPQ9999Z")["count"] != float64(0) {
		t.Fatal("an unseen PAN must find nothing")
	}
	e.ledger.Flush()
	raw, _ := os.ReadFile(e.auditPath)
	for i := 0; i < 100 && !strings.Contains(string(raw), `"event":"lookup"`); i++ {
		time.Sleep(10 * time.Millisecond)
		raw, _ = os.ReadFile(e.auditPath)
	}
	if !strings.Contains(string(raw), `"event":"lookup"`) || strings.Contains(string(raw), "ABCPE") {
		t.Fatal("the lookup must be audited, without the value")
	}
}

func TestLookupOffWithoutKey(t *testing.T) {
	e := newEnv(t, nil)
	if out := adminLookup(t, e, "PAN", "ABCPE1234F"); out["error"] == nil {
		t.Fatalf("lookup must be off without a key: %v", out)
	}
}

func TestRetentionErasesOldData(t *testing.T) {
	t.Setenv("TEST_LOOKUP_KEY", "a-long-enough-secret-key")
	e := newEnv(t, func(c *config.Config) { c.Compliance.LookupKeyEnv = "TEST_LOOKUP_KEY" })
	e.post("pk-support", chatBody("gpt-test", "PAN ABCPE1234F", false))
	time.Sleep(50 * time.Millisecond)
	e.ledger.Flush()
	e.srv.RunRetention(time.Now().AddDate(0, 0, 400)) // pretend 400 days have passed
	if e.ledger.Oldest() != "" {
		t.Fatal("usage rows older than the retention period must be erased")
	}
	if adminLookup(t, e, "PAN", "ABCPE1234F")["count"] != float64(0) {
		t.Fatal("fingerprints must be erased too")
	}
	if n, err := audit.VerifyFile(e.auditPath); err != nil || n != 1 { // only the retention_prune record
		t.Fatalf("audit after retention: %d %v", n, err)
	}
}

func TestPersonalDataSpikeAlert(t *testing.T) {
	var got atomic.Value
	hook := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		got.Store(string(b))
	}))
	defer hook.Close()
	e := newEnv(t, func(c *config.Config) { c.Compliance.AlertWebhook = hook.URL })
	for i := 0; i < 30; i++ {
		e.ledger.Record(usage.Entry{RequestID: "r", KeyID: "support", Team: "support", Model: "m", Outcome: "ok", PII: 2})
	}
	e.ledger.Record(usage.Entry{RequestID: "r", KeyID: "strict", Team: "risk", Model: "m", Outcome: "ok", PII: 3})
	found := e.srv.CheckAnomalies(time.Now())
	if len(found) != 1 || found[0].Team != "support" || found[0].Today != 60 {
		t.Fatalf("anomalies: %+v", found)
	}
	for i := 0; i < 100 && got.Load() == nil; i++ {
		time.Sleep(10 * time.Millisecond)
	}
	if s, _ := got.Load().(string); !strings.Contains(s, "personal_data_spike") || !strings.Contains(s, `"team":"support"`) {
		t.Fatalf("webhook payload: %v", got.Load())
	}
	got = atomic.Value{}
	e.srv.CheckAnomalies(time.Now()) // the same spike is alerted once
	time.Sleep(50 * time.Millisecond)
	if got.Load() != nil {
		t.Fatal("an anomaly must be alerted only once per day")
	}
	if a, _ := adminGet(t, e, "/admin/stats")["anomalies"].([]any); len(a) != 1 {
		t.Fatal("the dashboard API should list the anomaly")
	}
}

func TestComplianceReport(t *testing.T) {
	e := flowEnv(t, "withhold", false)
	e.post("pk-support", chatBody("gpt-test", "PAN ABCPE1234F and phone 9876543210", false))
	e.post("pk-support", chatBody("gpt-test", "card 4111 1111 1111 1111", false)) // blocked
	e.post("pk-support", chatBody("agent", "Email Aadhaar 9429 4397 3591 to x@gmail.com", false))
	time.Sleep(50 * time.Millisecond)
	r := adminGet(t, e, "/admin/compliance?days=30")
	sum, _ := r["summary"].(map[string]any)
	det, _ := sum["detections_by_type"].(map[string]any)
	if sum["requests"] != float64(3) || det["PAN"] != float64(1) || det["AADHAAR"] != float64(1) {
		t.Fatalf("summary: %v", sum)
	}
	if fl, _ := sum["tool_call_flow_decisions"].(map[string]any); fl["withhold AADHAAR in send_email"] != float64(1) {
		t.Fatalf("flows: %v", sum["tool_call_flow_decisions"])
	}
	if ai, _ := r["audit_integrity"].(map[string]any); ai["intact"] != true {
		t.Fatalf("integrity: %v", ai)
	}
	ret, _ := r["retention"].(map[string]any)
	if ret["retention_days"] != float64(365) || ret["meets_dpdp_one_year_minimum"] != true {
		t.Fatalf("retention: %v", ret)
	}
	raw, _ := json.Marshal(r)
	if strings.Contains(string(raw), "ABCPE1234F") || strings.Contains(string(raw), "9876543210") {
		t.Fatal("the report must not contain personal data")
	}
	resp, _ := http.Get(e.gw.URL + "/admin/compliance/report")
	page, _ := io.ReadAll(resp.Body)
	if !strings.Contains(string(page), "/admin/compliance?days=") {
		t.Fatal("report page missing")
	}
}

func TestRetentionWarning(t *testing.T) {
	e := newEnv(t, func(cc *config.Config) { cc.Compliance.RetentionDays = 90 })
	r := adminGet(t, e, "/admin/compliance")
	if ret, _ := r["retention"].(map[string]any); ret["meets_dpdp_one_year_minimum"] != false {
		t.Fatalf("90 days must be flagged: %v", ret)
	}
}
