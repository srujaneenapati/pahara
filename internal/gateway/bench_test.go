package gateway

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"sort"
	"testing"
	"time"
)

// TestOverheadReport measures the latency the gateway adds on top of the
// upstream call (redaction, injection scan, restore, usage + audit writes),
// by calling a local fake provider directly and through the gateway.
//
//	go test ./internal/gateway -run OverheadReport -v
func TestOverheadReport(t *testing.T) {
	if testing.Short() {
		t.Skip()
	}
	e := newEnv(t, nil)
	prompt := "Customer Asha Rao (PAN ABCPE1234F, phone 9876543210) asks: " +
		string(bytes.Repeat([]byte("please check the status of my loan application and the EMI schedule. "), 30))
	body, _ := json.Marshal(chatBody("gpt-test", prompt, false))
	client := &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: 4}}
	run := func(url string, auth bool) []time.Duration {
		var ds []time.Duration
		for i := 0; i < 400; i++ {
			req, _ := http.NewRequest("POST", url, bytes.NewReader(body))
			if auth {
				req.Header.Set("Authorization", "Bearer pk-support")
			}
			t0 := time.Now()
			resp, err := client.Do(req)
			if err != nil {
				t.Fatal(err)
			}
			io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
			if i >= 50 { // warm-up
				ds = append(ds, time.Since(t0))
			}
		}
		sort.Slice(ds, func(i, j int) bool { return ds[i] < ds[j] })
		return ds
	}
	direct := run(e.oa.srv.URL+"/chat/completions", false)
	via := run(e.gw.URL+"/v1/chat/completions", true)
	p := func(ds []time.Duration, q float64) time.Duration { return ds[int(float64(len(ds)-1)*q)] }
	t.Logf("prompt %d bytes with 2 PII values; %d requests each", len(prompt), len(direct))
	t.Logf("direct to provider:  p50 %v  p99 %v", p(direct, .5), p(direct, .99))
	t.Logf("through Pahara:      p50 %v  p99 %v", p(via, .5), p(via, .99))
	t.Logf("added by gateway:    p50 %v  p99 %v", p(via, .5)-p(direct, .5), p(via, .99)-p(direct, .99))
}
