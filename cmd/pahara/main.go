// Command pahara runs the gateway and its admin tools.
//
//	pahara serve -config pahara.yaml
//	pahara new-key                      generate an API key and its sha256 for the config
//	pahara verify-audit data/audit.jsonl
//	pahara scan "text to check"         run detection locally with the default policy
package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log"
	mrand "math/rand"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
	"time"

	"github.com/prometheus/client_golang/prometheus/promhttp"

	"github.com/srujaneenapati/pahara/internal/audit"
	"github.com/srujaneenapati/pahara/internal/config"
	"github.com/srujaneenapati/pahara/internal/gateway"
	"github.com/srujaneenapati/pahara/internal/guard"
	"github.com/srujaneenapati/pahara/internal/pii"
	"github.com/srujaneenapati/pahara/internal/usage"
)

func main() {
	if len(os.Args) < 2 {
		usage_()
	}
	switch os.Args[1] {
	case "serve":
		serve(os.Args[2:])
	case "new-key":
		b := make([]byte, 24)
		rand.Read(b)
		key := "pk-" + hex.EncodeToString(b)
		fmt.Printf("key:        %s\nkey_sha256: %s\n\nGive the key to the team; put only key_sha256 in the config.\n", key, config.HashKey(key))
	case "verify-audit":
		if len(os.Args) < 3 {
			usage_()
		}
		n, err := audit.VerifyFile(os.Args[2])
		if err != nil {
			fmt.Printf("TAMPERED after %d valid records: %v\n", n, err)
			os.Exit(1)
		}
		fmt.Printf("OK: %d records, chain intact\n", n)
	case "scan":
		if len(os.Args) < 3 {
			usage_()
		}
		text := os.Args[2]
		v := pii.NewVault()
		red, err := pii.NewRedactor(pii.DefaultPolicy()).Redact(guard.StripHidden(text), v)
		out := map[string]any{"pii": v.Found, "injection": guard.Heuristic{}.Scan(text, false)}
		if err != nil {
			out["blocked"] = err.Error()
		} else {
			out["redacted"] = red
		}
		b, _ := json.MarshalIndent(out, "", "  ")
		fmt.Println(string(b))
	case "fake-ids":
		n := 10
		if len(os.Args) > 2 {
			fmt.Sscan(os.Args[2], &n)
		}
		r := mrand.New(mrand.NewSource(time.Now().UnixNano()))
		fmt.Println("Invented IDs with valid checksums, for writing test sets (never use real ones):")
		fmt.Printf("%-16s %-12s %-17s %-21s %-12s %s\n", "AADHAAR", "PAN", "GSTIN", "CARD", "PHONE", "IFSC")
		for i := 0; i < n; i++ {
			fmt.Printf("%-16s %-12s %-17s %-21s %-12s %s\n", pii.FakeAadhaar(r), pii.FakePAN(r), pii.FakeGSTIN(r),
				pii.FakeCard(r), pii.FakePhone(r), pii.FakeIFSC(r))
		}
	default:
		usage_()
	}
}

func usage_() {
	fmt.Fprintln(os.Stderr, `usage:
  pahara serve -config pahara.yaml
  pahara new-key
  pahara verify-audit <audit.jsonl>
  pahara scan "<text>"
  pahara fake-ids [n]        invented IDs with valid checksums, for test sets`)
	os.Exit(2)
}

func serve(args []string) {
	fs := flag.NewFlagSet("serve", flag.ExitOnError)
	path := fs.String("config", "pahara.yaml", "config file")
	fs.Parse(args)

	cfg, err := config.Load(*path)
	if err != nil {
		log.Fatal(err)
	}
	if err := os.MkdirAll(cfg.DataDir, 0o750); err != nil {
		log.Fatal(err)
	}
	ledger, err := usage.Open(filepath.Join(cfg.DataDir, "usage.db"))
	if err != nil {
		log.Fatal(err)
	}
	auditPath := filepath.Join(cfg.DataDir, "audit.jsonl")
	if n, err := audit.VerifyFile(auditPath); err != nil && !errors.Is(err, os.ErrNotExist) {
		log.Fatalf("refusing to start: audit log failed verification after %d records: %v", n, err)
	} else if err == nil {
		log.Printf("audit log verified: %d records", n)
	}
	al, err := audit.Open(auditPath)
	if err != nil {
		log.Fatal(err)
	}
	s, err := gateway.New(cfg, ledger, al, auditPath, gateway.Options{})
	if err != nil {
		log.Fatal(err)
	}
	bgCtx, bgCancel := context.WithCancel(context.Background())
	defer bgCancel()
	s.StartBackground(bgCtx) // retention (daily) and personal-data spike alerts (every 5 minutes)

	srv := &http.Server{Addr: cfg.Listen, Handler: s.Handler(), ReadHeaderTimeout: 10 * time.Second}
	if cfg.MetricsListen != "" {
		go func() {
			mux := http.NewServeMux()
			mux.Handle("/metrics", promhttp.Handler())
			log.Printf("metrics on %s/metrics", cfg.MetricsListen)
			log.Println(http.ListenAndServe(cfg.MetricsListen, mux))
		}()
	}
	go func() {
		log.Printf("pahara gateway listening on %s (%d models, %d keys, %d policies)",
			cfg.Listen, len(cfg.Models), len(cfg.Keys), len(cfg.Policies))
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Fatal(err)
		}
	}()
	sig := make(chan os.Signal, 1)
	signal.Notify(sig, syscall.SIGINT, syscall.SIGTERM)
	<-sig
	log.Println("shutting down: draining requests")
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	srv.Shutdown(ctx)
	al.Close()
	ledger.Close()
}
