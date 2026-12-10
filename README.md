<div align="center">

# Pahara

**A self-hosted AI gateway for Indian companies.**
Redacts Aadhaar, PAN, UPI and other personal data before it reaches an LLM, blocks prompt injection, controls spend, and keeps a tamper-evident audit log.

[![Go](https://img.shields.io/badge/Go-1.24-00ADD8?logo=go&logoColor=white)](go.mod)
[![OpenAI compatible](https://img.shields.io/badge/API-OpenAI--compatible-412991?logo=openai&logoColor=white)](#api)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](docker-compose.yml)
[![DPDP](https://img.shields.io/badge/DPDP_Rules-2025-FF9933)](#dpdp-compliance-pack)

[Quick start](#quick-start) · [Features](#features) · [How it works](#how-it-works) · [Results](#measured-results) · [Configuration](#configuration) · [Full write-up](docs/RESULTS.md)

</div>

---

## Overview

**Pahara** (Hindi for *guard*) sits between your applications and the models they call: OpenAI, Anthropic, or self-hosted models such as Ollama and vLLM. Apps change two lines (the base URL and the API key), and any OpenAI SDK keeps working.

```
  your apps ── OpenAI SDK ──►  PAHARA  ──► OpenAI / Anthropic / Ollama / vLLM
                               │  auth · budget · strip hidden characters
                               │  injection scan · PII redact ──► model sees [[PAN_1]]
                               │  cache (redacted key) · route cheap/strong · failover
                               │  restore reply ◄── (streaming too)
                               └─ usage ledger · hash-chained audit log · metrics · dashboard
```

Personal data is replaced with placeholders such as `[[PAN_1]]` before the request leaves your network, and the real values are put back into the model's reply. The model never sees them, and your app gets a normal answer.

> Pahara provides technical controls. It is not legal advice and does not by itself make an organisation DPDP-compliant.

## Features

| | |
|---|---|
| 🛡️ **Indian PII redaction** | Aadhaar, PAN, GSTIN, UPI, IFSC, phone, cards, passport, voter ID, bank accounts, patient/policy/employee IDs, DOB, and more, all with checksum validation where one exists. Restored in replies, including streamed ones. |
| 🧠 **Names and addresses (ML)** | A fine-tuned MuRIL model tags people and Indian addresses in English, Hinglish and Indian scripts. Served as an optional sidecar (PyTorch or ONNX). |
| 🚫 **Prompt-injection defence** | Scans user input *and* tool output (web pages, emails, files an agent reads), and strips hidden Unicode characters. Each policy chooses whether to flag or block. |
| 🔀 **Agent data-flow rules** | Controls which kinds of personal data each tool call may carry and where it may send them (for example, no Aadhaar in `send_email` to outside domains). |
| 💸 **Cost control** | Per-team keys, model allow-lists, monthly budgets, rate limits, a learned cheap/strong router, provider failover, and a reply cache that holds no personal data. |
| 📜 **Tamper-evident audit** | A SHA-256 hash-chained log of every request. It stores counts and types only, never the prompt text or the personal data. |
| 📋 **DPDP compliance pack** | Retention with a verifiable chain, a printable compliance report, data-principal lookups by keyed fingerprint, and spike alerts. |
| 📊 **Observability** | A built-in dashboard and Prometheus metrics for spend, savings, detections, latency and ML-detector health. |

## Quick start

No API keys are needed: the `mock` model echoes what it received, so you can see redaction working.

```bash
git clone https://github.com/srujaneenapati/pahara.git && cd pahara
go build -o bin/pahara ./cmd/pahara
PAHARA_ADMIN_KEY=admin ./bin/pahara serve -config pahara.example.yaml

# in another terminal
./scripts/demo.sh
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="pk-dev-support")
client.chat.completions.create(
    model="mock",
    messages=[{"role": "user",
               "content": "Customer PAN ABCPE1234F wants a refund to asha@okicici"}],
)
# The provider receives: "Customer PAN [[PAN_1]] wants a refund to [[UPI_ID_1]]"
```

To use real models, set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`, or point the `local` provider at Ollama.

### Docker

```bash
docker compose up -d --build                                              # gateway on :8088, metrics on :9091
docker compose -f docker-compose.yml -f docker-compose.ml.yml up -d       # + name/address ML service
```

## How it works

### What is detected

| Type | Validation |
|---|---|
| Aadhaar | 12 digits, first digit 2–9, **Verhoeff** check digit |
| GSTIN | State code, embedded PAN, **mod-36** check character |
| Card | Issuer prefix (Visa, Mastercard, RuPay, Amex…) + **Luhn** |
| PAN | 10-character structure with a valid holder-type letter, any case |
| UPI ID | `handle@psp`, distinguished from email addresses |
| Phone | Indian mobile, optional `+91` / `0` |
| Passport, voter ID, bank account | Structure **and** a nearby context keyword |
| Patient, customer, employee, policy IDs, UAN, DL, vehicle | Label- and context-aware rules |
| Date of birth, age, dates | Range-checked |
| Secrets | OpenAI / Anthropic / AWS / GitHub / Google / Slack keys, JWTs, private keys |
| **Person, address** | ML detector (MuRIL), optional per policy |

Each policy picks an action per type: `redact` (reversible placeholder), `mask` (irreversible, e.g. `XXXXX-X3210`), `block`, or `allow`. By default everything is redacted, and cards and secrets are blocked.

### Request pipeline

1. **Authenticate** the team key and check its model allow-list, budget and rate limit.
2. **Sanitise:** strip hidden characters and scan for prompt injection.
3. **Redact:** rules and checksums run first, then the ML detector. Values go into a per-request vault.
4. **Cache / route:** look up the cache by its *redacted* key, then choose the cheap or strong model, with failover.
5. **Restore:** put the real values back into the reply. In streams, placeholders split across chunks are handled.
6. **Record:** write to the usage ledger, the hash-chained audit log and the metrics.

## Measured results

| Metric | Result |
|---|---|
| Added latency (2 KB prompt, full pipeline) | **p50 0.36 ms · p99 1.2 ms** |
| Rule-based detection throughput | **97 MB/s** |
| Leak rate on a blind 41-message test, core ID types | **0 of 52 values** |
| Overall recall / precision on that blind test | **92.8% / 97.0%** |
| ML name detection, real hand-labelled data (F1) | **89.9 English · 90.8–95.1 across Hindi, Bengali, Marathi, Tamil, Telugu** |
| Answer quality with redaction (Llama 3.2 3B) | No measurable loss versus sending raw data |
| Cache hit rate, redacted key vs raw-text key (simulated) | **84.6% vs 54.4%** |
| Learned router AUC on 10k real prompts | **0.766** (heuristic: 0.557) |

Methods, blind-test protocol, failure analysis and negative results are in **[docs/RESULTS.md](docs/RESULTS.md)**.

## Configuration

Copy [`pahara.example.yaml`](pahara.example.yaml) to `pahara.yaml` and edit it. Excerpt:

```yaml
listen: ":8080"
metrics_listen: ":9090"
admin_key_env: PAHARA_ADMIN_KEY

providers:
  openai:    { type: openai, api_key_env: OPENAI_API_KEY }
  anthropic: { type: anthropic, api_key_env: ANTHROPIC_API_KEY }
  local:     { type: openai, base_url: http://localhost:11434/v1 }   # Ollama / vLLM

# Agent data-flow rules
tool_rules:
  - tools: ["send_email", "*_email"]
    deny: [AADHAAR, PAN, PATIENT_ID, BANK_ACCOUNT]
    unless_arg: { name: to, matches: "@yourcompany\\.com$" }
    action: withhold
```

Generate a team key with `./bin/pahara new-key`. Only its SHA-256 goes in the config.

## API

| Endpoint | Description |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible, streaming and non-streaming |
| `GET /v1/models` | Models this key may use |
| `POST /v1/pahara/scan` | Preview what would be redacted or flagged |
| `GET /admin/dashboard` | Cost and safety dashboard |
| `GET /admin/stats?days=30` | Spend, savings, cache hits and outcomes |
| `GET /admin/usage` | Spend per team and model, budget status |
| `GET /admin/audit/verify` | Verify the audit chain |
| `GET /admin/compliance/report` | Printable DPDP compliance report |
| `POST /admin/lookup` | Data-principal lookup by keyed fingerprint |
| `:9090/metrics` | Prometheus metrics |

Useful response headers: `X-Pahara-Cache`, `X-Pahara-Model`, `X-Pahara-Route-Score`, `X-Pahara-Flow`.

### CLI

```bash
pahara serve -config pahara.yaml        # run the gateway
pahara new-key                          # generate a team API key
pahara scan "text to check"             # run detection locally
pahara verify-audit data/audit.jsonl    # check the audit chain
```

## DPDP compliance pack

- **Retention:** records are erased after `retention_days` (default 365). Each erasure is itself recorded in the hash chain, so the log stays verifiable.
- **Compliance report:** shows data processed by type and team, configured controls, where data can flow, audit integrity and detector outages. It contains no personal data.
- **Data-principal lookups:** answer "which requests involved my PAN?" using HMAC fingerprints. The identifiers themselves are never stored.
- **Spike alerts:** flag a team whose detections jump to 3× its 7-day average, and send a webhook.

## Project structure

```
cmd/pahara/          Server and CLI entry point
internal/
  pii/               Detectors, validators (Verhoeff, GSTIN, Luhn), redaction, streaming restore
  guard/             Prompt-injection scanner, hidden-character stripping
  flow/              Agent tool-call data-flow rules
  cache/             Redacted-key exact cache, experimental semantic cache
  router/            Cheap/strong routing, rate limiting
  provider/          OpenAI-compatible, Anthropic (translated), mock
  gateway/           HTTP API, pipeline, dashboard, compliance, metrics
  audit/             Hash-chained audit log
  usage/             SQLite usage ledger and budgets
  config/            YAML configuration
ml/                  Name/address detector: data generation, training, ONNX export, service
eval/                Answer-quality, whole-system and real-data evaluations
deploy/              Deployment manifests
examples/            SDK usage examples
scripts/             Offline demo
docs/                Design notes and full experimental results
```

## Testing

```bash
go test -race ./...
```

The suite includes detector look-alikes (wrong check digits, missing context), redaction round trips, streaming restore under random chunk splits, and end-to-end runs against fake OpenAI and Anthropic servers. These runs prove that **raw personal data never reaches the provider**. The suite also covers audit tamper detection, cache privacy, routing, failover and budgets.

## Roadmap

- [x] Core gateway, PII redaction, audit log
- [x] ML name/address detector with blind evaluation and ONNX export
- [x] Privacy-safe cache, learned routing, failover, rate limits, dashboard
- [x] Agent data-flow control, DPDP compliance pack
- [ ] Prompt-injection classifier, Presidio comparison
- [ ] Helm chart, HA deployment, SSO, load tests
- [ ] Pilot deployments

**Known gaps:** name and address detection needs the ML service. Anthropic tool-calling is not translated yet. The injection detector is a heuristic first layer.

## Author

Built by **[Eenapati Srujan](https://github.com/srujaneenapati)**.
