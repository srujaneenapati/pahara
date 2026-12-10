package config

import "testing"

// The shipped example configs must load and validate.
func TestExampleConfigsLoad(t *testing.T) {
	for _, p := range []string{"../../pahara.example.yaml", "../../deploy/pahara-ml.yaml", "../../eval/eval.yaml"} {
		c, err := Load(p)
		if err != nil {
			t.Fatalf("%s: %v", p, err)
		}
		if p != "../../eval/eval.yaml" && (len(c.Routes) != 2 || !c.Cache.Enabled) {
			t.Fatalf("%s: routes/cache not parsed: %+v", p, c.Cache)
		}
	}
}

func TestSystemEvalConfigLoads(t *testing.T) {
	c, err := Load("../../eval/system.yaml")
	if err != nil {
		t.Fatal(err)
	}
	if c.MLDetector.URL != "http://127.0.0.1:8090" {
		t.Fatalf("ml url %q", c.MLDetector.URL)
	}
}
