# Pahara — design notes, experiments and measured results

**Pahara** ("guard") sits between a company's apps and the AI models they use
(OpenAI, Anthropic, or self-hosted models). Every request passes through it:

- **Indian personal data is redacted** before it leaves the company (Aadhaar,
  PAN, GSTIN, UPI IDs, IFSC, phone numbers, cards, passport/voter ID, bank
  accounts, emails, IP addresses, API keys), then **restored in the model's
  reply**, so apps keep working normally.
- **Prompt injection is detected** in user input and, more importantly, in tool
  output (web pages, emails, files an agent reads), and can be blocked.
- **Spend is controlled and cut**: per-team API keys, model allow-lists,
  monthly budgets, rate limits, a privacy-safe reply cache, automatic routing
  of easy questions to cheaper models, and failover when a provider is down.
- **Every request is recorded** in a tamper-evident audit log that never
  contains the prompt text or the personal data itself.

Apps change two lines: the base URL and the API key. Any OpenAI SDK works.

```
  your apps ── OpenAI SDK ──►  PAHARA  ──► OpenAI / Anthropic / Ollama / vLLM
                               │  auth · budget · strip hidden chars
                               │  injection scan · PII redact ──► model sees [[PAN_1]]
                               │  cache (redacted key) · route cheap/strong · failover
                               │  restore reply ◄── (streaming too)
                               └─ usage ledger · hash-chained audit log · metrics · dashboard
```

## Why this, why now

- India's **DPDP Rules were notified in November 2025** with an 18-month phased
  rollout; most obligations, including security safeguards and breach
  reporting, apply from **May 2027**. Companies are preparing now.
- Employees and apps routinely paste customer data into AI tools. Most
  redaction tools are built for Western formats (SSNs, US phone numbers) and
  miss Aadhaar, PAN, GSTIN and UPI IDs.
- AI gateways are a proven category (Portkey was acquired by Palo Alto
  Networks in 2026; Lakera by Check Point in 2025), but they are generic.
  Pahara focuses on Indian data formats, DPDP evidence and self-hosting with
  data kept in India.

> Pahara helps with technical controls; it is not legal advice and does not by
> itself make an organisation DPDP-compliant.

## Quick start (no API keys needed)

```bash
go build -o bin/pahara ./cmd/pahara
PAHARA_ADMIN_KEY=admin ./bin/pahara serve -config pahara.example.yaml
./scripts/demo.sh            # in another terminal
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="pk-dev-support")
client.chat.completions.create(model="mock", messages=[{"role": "user",
    "content": "Customer PAN ABCPE1234F wants a refund to asha@okicici"}])
```

The `mock` model echoes what it received, so you can see redaction work
without an API key. Add `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` to use real
models, or point the `local` provider at Ollama.

Docker: `docker compose up -d --build` (gateway on :8088, metrics on :9091).

## What is detected and how

| Type | How it's validated |
|---|---|
| Aadhaar | 12 digits, first digit 2–9, **Verhoeff check digit** |
| GSTIN | state code 01–38/97/99, embedded PAN shape, **mod-36 check character** |
| Card | issuer prefix (Visa, Mastercard, RuPay, Amex…) + **Luhn** |
| PAN | 10-char structure with valid holder-type letter |
| UPI ID | `handle@psp` (distinguished from email: no dot in the PSP) |
| Phone | Indian mobile (6–9 start), optional +91/0 |
| IFSC, email, IPv4 | structure |
| Passport, voter ID, bank account | structure **and** a context keyword nearby |
| Secrets | OpenAI/Anthropic/AWS/GitHub/Google/Slack keys, JWTs, private keys |

Checksums are why false positives stay low: a random 12-digit order number
passes the Verhoeff check only 1 time in 10.

Per-team **policies** choose an action per type: `redact` (placeholder,
restored in the reply), `mask` (irreversible, e.g. `XXXXX-X3210`), `block`
(reject the request), or `allow`. Default: redact everything; block cards and
secrets.

## Measured performance

On a 2-vCPU cloud VM:

| | |
|---|---|
| PII detection throughput | **97 MB/s** (≈11 µs per KB of prompt) |
| Latency added per request (2 KB prompt, redaction + injection scan + restore + usage + audit) | **p50 0.36 ms, p99 1.2 ms** |

For scale: a typical LLM call takes 500–3000 ms.

How it got there (`go test ./internal/gateway -run OverheadReport -v`):

| Change | Added latency p50 |
|---|---|
| First version | 2.7 ms |
| Usage writes batched in a background transaction | 1.75 ms |
| Keyword prefilters before the injection regexes (profiling showed 76% of time there) | **0.36 ms** |

Detection itself went from 2 MB/s to 97 MB/s by replacing "run 13 regexes over
the whole text" with one linear pass that finds candidate windows (digit runs,
upper-case tokens, text around `@`) and runs each regex only on those.

## Experiment: does hiding the data hurt the model's answers?

A gateway that hides data is useless if the model then refuses or garbles the
reply. We measured this on **Llama 3.2 3B** (via Ollama, on a MacBook Air):
8 realistic business tasks containing Indian personal data, 3 runs each at
temperature 0.7 (`eval/placeholder_eval.py`), with a **control group** that
sends the raw data straight to the model with no gateway.

**Round 1** (first versions):

| Variant | Refused | Fidelity* | Invented tokens |
|---|---|---|---|
| Tokens `[[PAN_1]]` + explanatory note | 12% | 92% | 21% |
| Tokens, no note | 12% | 58% | 0% |
| Synthetic fake values (`ZZZPZ0001Z`) | 25% | 58% | 0% |

**Round 2** (after fixes, with the control group):

| Variant | Refused | Fidelity* | Invented tokens |
|---|---|---|---|
| **No gateway: raw data straight to the model** | 12% | 71% | 0% |
| **Pahara: tokens + note** | **12%** | **79%** | **0%** |
| Pahara: synthetic fake values | 25% | 75% | 0% |

\*Fidelity: the final reply contains every original value the task needed.

Conclusions:
- **Pahara adds no refusals.** Llama refuses 12% of these tasks even with the
  raw data and no gateway (it refuses the KYC-email task every time), so those
  refusals come from the task, not from redaction.
- **No loss in answer quality.** Fidelity through Pahara matched or beat the
  raw-data baseline. With 24 runs per variant the gap is within noise, so the
  claim is "no measurable loss", not "better".
- **The first note made small models refuse.** It said "personal data has been
  replaced". A neutral wording ("reference tokens filled in by the
  application") fixed that.
- **Without a note, models garble tokens** (`PAN_1`, `[PHONE_1]`).
- **Our hypothesis that realistic fake values would beat tokens was wrong.**
  They doubled refusals; the refusal reasons ("could be used in a phishing
  scam") show the model reacts to data that *looks* real. Synthetic mode stays
  available (`placeholder_style: synthetic`), but tokens + note is the default.
- **Models invent tokens by imitation** (`[[VENDOR_NAME]]`). Pahara rewrites
  unknown tokens into normal template fields (`[vendor name]`): 21% → 0%.
- **Models mangle tokens inside JSON** (`"PAN_1"`, `[["PAN_1"]]`). Restore now
  accepts these variants when the name exists in the request's vault, keeping
  JSON quotes valid.

**Round 3** (after the JSON fix):

| Variant | Refused | Fidelity* | Invented tokens |
|---|---|---|---|
| No gateway: raw data straight to the model | 12% | 67% | 0% |
| **Pahara: tokens + note** | **12%** | **88%** | **0%** |

Through Pahara, **every reply that wasn't a refusal had all values correct
(21 of 21)**. The only failures were refusals of the KYC-email task, which the
model also struggles with on raw data. Pahara's fidelity is higher than the
raw-data baseline (21/24 vs 16/24), but with this sample the difference is not
statistically significant (Fisher exact test p ≈ 0.17), so the defensible claim
remains: **no measurable loss from redaction**.

## ML detector: names and addresses

Patterns can't find "Venkata Ramana Murthy" or "Flat 12, Lotus Apartments,
Anna Nagar, Chennai". `ml/` trains a small multilingual DistilBERT to tag
**PERSON** and **ADDRESS** spans in Indian business text: regional names
from across India, Indian address formats, code-mixed Hinglish/Tenglish and
lower-case chat. It is served by `ml/serve.py` and enabled per policy
(`ml: true`), with fail-open or fail-closed behaviour if the service is down.
See [ml/README.md](../ml/README.md).

Results so far (F1 = balance of precision and recall; "overlap" means the
prediction overlaps the true span, so the value gets hidden, which is what matters
for redaction):

| Test set | Model | F1 exact | F1 overlap | Recall (overlap) |
|---|---|---|---|---|
| Synthetic, names never seen in training | full (20K examples, Mac GPU) | 99.1% | 99.9% | 100% |
| Off-template probe (30, written outside the generator, tuned against) | full | 96.0% → 100% | 100% | 100% |
| **Hand-written set (50, independent when first run)** | **full, first data** | **31.1%** | **63.4%** | 71.8% |
| Hand-written set, now the development set | full, round-2 data | 70.1% | 82.8% | 91.5% |
| **Blind hand-written test set, round 2 (50, never studied)** | **DistilBERT, round-2 data** | **51.4%** | **72.6%** | **85.5%** |
| Round-2 blind set + first set, now the 100-example development set | MuRIL, round-3 data, threshold 0.3 | – | 86.7% | 93.2% |
| **Fresh blind test set, round 3 (74, no overlap with dev sets)** | **MuRIL, round-3 data, threshold 0.3** | **85.4%** | **93.0%** | **93.6%** |

Round 3 (`ml/run_round3.sh`) added about 2,000 messages written by a local
Llama 3.2 around names and addresses chosen by the generator, switched to
**MuRIL** (Google's BERT for Indian languages and transliterated text), and
tuned the entity threshold (the recall knob) on the development set only. On a
fresh blind set, precision rose from 63% to 92%, every address was caught with
exact boundaries, and 92.2% of names were caught. Caveat: the round-3 blind
set has more ordinary messages and fewer addresses than round 2's, so part of
the jump may come from an easier set. MuRIL takes 9.6 ms per message on an
M-series MacBook Air GPU.

Process note: the first attempt at the round-3 blind set turned out to be an
accidental copy of the development set (caught because its counts matched
exactly). The labelling tool now refuses blind sets that share examples with
the development sets.

The key finding: **99% on synthetic data became 31% on independent
hand-written text.** The model had learned the generator's templates. The
hand-written set exposed six failure patterns: multi-line forms (spans running
into the next field label), names that are ordinary words ("Hope", "Sunny",
"Asha"), Indian-language particles glued to names ("gariki", "kitta",
"avrige"), unreliable address starts, deities and brands ("Lakshmi Devi idol",
"Dr Lal PathLabs") and "Last, First" email headers. New generator families for
each pattern, plus a rule that a name never spans a line break, lifted the
development-set score from 40.7% to 67.5% at the same training budget.

Because those fixes were designed from the development set (and reuse a few of
its phrases), the development score is optimistic. The **blind test set**,
written after the fixes and never used for tuning, gives the honest number:
**51.4% exact / 72.6% overlap F1, catching 85.5% of names and addresses**
(about 10 points below the development set, which is the overfitting).

How to read that for a privacy gateway: recall is what matters most, because
a miss leaks data while a false alarm only hides a word. About 1 in 7 names on
hard, real-world-style text still slips through, and address boundaries are
often imperfect (every address is caught, but only 40% with exact edges), so
part of an address can leak. Precision is 63%: words like room or company
names get over-redacted, which is safe but can make answers worse. The ML
layer substantially reduces leaks but should not be relied on alone.

### Round 4 and the final configuration (fixed before the final exam)

Round 4 added ~1,500 Llama-written messages targeting the names the model
still missed, trained MuRIL for 3 epochs, and tested model combination and
honorific rules on the 174-example development set:

| Configuration (development set) | Threshold | Precision | Recall | F1 |
|---|---|---|---|---|
| Round-3 MuRIL alone | 0.3 | 0.847 | 0.933 | 0.888 |
| Round-4 MuRIL alone | 0.4 | 0.878 | 0.924 | 0.900 |
| Round-4 MuRIL + honorific rules | 0.4 | 0.863 | 0.924 | 0.893 |
| Round-4 + round-3 MuRIL (union) | 0.3 | 0.817 | 0.951 | 0.879 |
| Round-4 + round-3 MuRIL (union) + rules | 0.3 | 0.805 | 0.951 | 0.872 |
| Round-4 MuRIL + DistilBERT (union) + rules | 0.4 | 0.770 | 0.938 | 0.846 |

Findings: single-model recall plateaus around 92–93%; combining two MuRIL
models trained on different data passes 95%. **The honorific rules did not
help**: the model had already learned those patterns, so the rules only added
false alarms. They stay in the code, switched off.

**Pre-registered modes**, chosen on development data and recorded here
before the final 100-example exam was written:

| Mode | Setup | Dev precision | Dev recall |
|---|---|---|---|
| High-recall | union of round-4 and round-3 MuRIL, threshold 0.3, no rules | 0.817 | 0.951 |
| Balanced | round-4 MuRIL alone, threshold 0.4 | 0.878 | 0.924 |

**Final exam results** (100 new examples with no overlap with the development
data: 78 names, 18 addresses, 18 examples with no personal data; evaluated once).
The exam was written partly by hand and partly with AI assistance. Because
part of the training data is also LLM-written, the AI-written part may share
style with the training data, so these numbers may be somewhat optimistic; a
fully hand-written exam would be the stricter test.

| Mode | Precision | Recall | F1 (overlap) | F1 (exact) | Names caught | Addresses caught | Latency (M-series Mac GPU) |
|---|---|---|---|---|---|---|---|
| High-recall | 81.5% | **91.7%** | 86.3% | 71.6% | 93.6% | 83.3% | 16 ms |
| **Balanced (default)** | **90.5%** | 89.6% | **90.1%** | **75.4%** | 91.0% | 83.3% | 9 ms |

- The 95% recall target was **not** reached on the exam: high-recall mode
  scored 3.4 points below its development score, the usual optimism of a
  development set.
- **Balanced mode is the default**: nearly the same recall, 9 points higher
  precision and half the latency.
- Addresses dropped from 100% (development) to 83% recall (3 of 18 missed):
  the exam contains address styles the training data does not cover. That is
  the next thing to fix, using new development data, never this exam.
- Across the project, F1 on independent hand-written text rose from
  **63.4% to 90.1%** (overlap) and from **31.1% to 75.4%** (exact boundaries).


**Shipping:** both modes run in one detector service and each team's policy
picks one (`ml_mode: high_recall` for banks/hospitals). Exported to ONNX, the
MuRIL detector runs **2.7x faster on CPU with identical accuracy** (18.5 → 6.8 ms
per message). Default int8 quantisation silently destroyed it (recall 92% → 7%);
fixed int8 still cost 1.7 points of recall, so fp32 ONNX is the default and
int8 is an opt-in behind an accuracy gate. `docker compose -f
docker-compose.yml -f docker-compose.ml.yml up` starts the gateway and the
model service together.

Known limits: non-Latin scripts aren't in the training data yet (the Hindi
word "नमस्ते" was tagged as a name). ML adds latency: ~59 ms per request on a 2-vCPU server with PyTorch
(0.5 ms for patterns alone); ONNX cuts that substantially (2.7x for MuRIL with
identical accuracy).

### Name detection on real, hand-labelled public data

My blind sets were small (100 examples, roughly ±5 points) and not fully
independent of how the training data was written. So the detector is now also tested on large public data labelled
by hand (`ml/realdata.py`, `ml/run_real.sh`):

- **Few-NERD** (CC-BY-SA-4.0): 5,000 English Wikipedia sentences, 2,865 person names
- **Naamapadam** (AI4Bharat, CC0): hand-labelled test sets in Hindi, Bengali,
  Marathi, Tamil and Telugu, in their own scripts (459–790 names each)

Neither marks postal addresses, so these measure PERSON only.

**First finding, a bug in my code (fixed):** every word in Indian scripts was being
cut in half (`'ग', 'ुजरात'`). Vowel signs such as "ु" are Unicode combining
marks, and my word-joining check used `isalnum()`, which rejects them. The fix
(`spans._wordch`) raised Hindi F1 from 40.6 to 50.2 on the same model, without
changing English.

**Small test model** (DistilBERT, 5k synthetic examples), used to build and
check the pipeline. Overlap scoring with 95% bootstrap intervals:

| test set | recall | precision | F1 |
|---|---:|---:|---:|
| Few-NERD English | 75.5 [73.1–77.7] | 73.7 [71.8–75.4] | 74.6 [73.0–76.0] |
| Hindi | 77.8 [71.5–83.0] | 37.0 [34.1–39.2] | 50.2 [47.5–52.3] |
| Bengali | 81.7 [75.0–87.3] | 38.8 [35.3–42.4] | 52.6 [49.1–56.5] |
| Marathi | 85.4 [82.3–88.0] | 37.3 [34.4–40.0] | 51.9 [49.1–54.8] |
| Tamil | 86.6 [83.3–89.9] | 30.6 [27.9–32.9] | 45.2 [41.9–47.9] |
| Telugu | 73.4 [67.9–79.1] | 36.6 [33.6–39.7] | 48.9 [45.9–52.1] |

The small model raises 2–3 false alarms per real name in Indian scripts,
calling "Gujarat High Court" and "social media" people. The shipped MuRIL
model, pre-trained on Indian languages, does far better (below).

**The shipped model (MuRIL v3) before and after training on real names**
(`run_real.sh`): 20,000 real Naamapadam sentences (4,000 per language, 30%
with no names) and 15,000 Few-NERD sentences were added to the synthetic and
LLM data. The test sets were never used for training or for choosing the
epoch. Overlap F1 for PERSON, with recall in brackets:

| test set | v3 (shipped) | v4 (+ real names) |
|---|---:|---:|
| Few-NERD English, 2,865 names | 82.4 (R 84.1) | **89.9** (R 94.1) |
| Hindi, 790 names | 89.4 (R 84.2) | **95.1** (R 96.6) |
| Bengali, 459 names | 78.0 (R 68.2) | **90.8** (R 89.8) |
| Marathi, 704 names | 85.7 (R 79.0) | **94.0** (R 95.3) |
| Tamil, 484 names | 86.3 (R 81.0) | **92.3** (R 91.5) |
| Telugu, 609 names | 87.3 (R 82.3) | **93.3** (R 94.7) |
| my hand-written dev set (English, all types) | 90.2 | 89.5 |

Every real test improved by more than its 95% interval, and precision
stayed at 86–94%. MuRIL already handled Indian scripts well before
(91–95% precision) without any Indian-script training data. Its weakness
was recall, and real names fixed most of that.

**The cost:** on my dev set, address recall fell from 97.8% to 91.3% (3 more
of 46 addresses missed), and name recall fell from 91.1% to 88.8% (within
noise on 174 examples). The likely cause is that the public data labels place
names ("Gujarat", "Mumbai") as "not an entity", because it doesn't mark
addresses. So v5 (`run_real2.sh`) excludes place-name words from the loss
instead (`IGNORE` spans, -100 labels). The test files stay identical, so
v3/v4/v5 are compared on exactly the same data.

**v5, a fix that backfired.** Ignoring place names in training brought dev
address recall back from 91.3% to 95.7%, but precision fell on every test:
English 86.0 → 74.2, Indian languages down 4–8 points, dev 89.7 → 83.1, with
F1 2–6 points worse everywhere. The "Mumbai is not an entity" labels were doing
two jobs. They cost a little address recall, but they also taught the model
that place names are not people. So v5 was dropped.

**What ships** (chosen on these measurements, before any further test):

| mode | models | dev recall | dev F1 | real tests |
|---|---|---:|---:|---|
| balanced | v4 | 89.3% | 89.5 | best on all six (F1 89.9–95.1) |
| high recall | v4 + v3 (a span counts if either finds it) | 93.8% (addresses 95.7%) | 88.8 | not yet measured as a pair |

Speed of v4 on the Mac CPU (dev set, 174 examples): PyTorch 16.3 ms, ONNX
fp32 6.4 ms with identical accuracy (F1 89.5), and ONNX int8 4.3 ms with F1
88.4. The service uses fp32 by default: 2 ms is not worth one more missed name
in a hundred.

v4 replaces v3 in balanced mode on the strength of 7,000+ real hand-labelled
names. Its slightly lower dev F1 (89.5 vs 90.2) is within noise on 174
examples. In high-recall mode, v3 covers most of v4's address misses.
**Still open:** address recall needs its own fix (more varied address
training data rather than changing the place-name labels), and that needs a
fresh blind test, because the dev set has now been used to choose between these
models.

### Whole-system blind test (the leak rate)

100 messages written for this test (support chats, KYC notes, hospital notes,
WhatsApp-style messages; English and Hinglish), with every kind of personal
data marked. IDs with checksums come from `pahara fake-ids`. They ran through
the real gateway with rules, checksums and the v4 model together
(`eval/system_eval.py`, run once, scores only). How the messages were drafted was
not recorded, so treat the set as not fully independent. 24 of the
messages contain no personal data.

| policy | values leaked to the provider | messages with any leak | recall (95% CI) | precision |
|---|---:|---:|---:|---:|
| balanced (`default`) | **22 of 145 (15.2%)** | 20 of 76 (26.3%) | 83.4% (77.3–89.5) | 94.5% |
| strict (high recall) | **15 of 145 (10.3%)** | 14 of 76 (18.4%) | 84.1% (77.9–90.2) | 94.6% |

Per type (balanced): PERSON recall 97.9% (precision 94.0%), PHONE 96.8%,
EMAIL, PASSPORT, VOTER_ID, ADDRESS (only 2) and AADHAAR 100%,
BANK_ACCOUNT 76.2%, UPI_ID 66.7%, and **PAN 6.2%**.

**What the test found:**
- **Lower-case PANs** (`pan no. abcpe1234f`) caused 15 of the 22 leaks. The PAN
  rule only accepted capitals, and every one of my own tests wrote PANs in
  capitals. Without that one gap the leak rate would be about 5%.
- **Coverage gap:** all 40 values of types Pahara had no detector for leaked:
  patient IDs (10), age (9), date of birth (5), dates (4), policy numbers (4),
  employee IDs (3), driving licences (2), UAN, customer ID and vehicle number.
  For a hospital that matters: a patient ID plus a date of birth identifies a person.

These numbers stay as the blind result. Fixes made because of them are
reported separately below, measured on the same set, which is no longer blind
once we've used it to decide what to fix.

**Fixes made because of this test** (written from the per-type totals, without
looking at individual messages):
- PANs in any case (`abcpe1234f`). Lower- and mixed-case tokens must still
  match the strict structure, including a valid holder-type letter in 4th place.
- Bank-account numbers written in groups (`5010 0234 5678 90`), more
  account words (`ac no`, `khata`, `savings`), and a checksum-valid 12-digit
  number after "a/c" is an account number unless the text says Aadhaar.
- New detectors: `DATE_OF_BIRTH`, `AGE` ("age 54", "54 yrs", "45/M"),
  `PATIENT_ID` (UHID, MRN, IP/OP no.), `POLICY_NUMBER`, `EMPLOYEE_ID`,
  `CUSTOMER_ID` (CRN, CIF), `UAN`, `DRIVING_LICENSE` and
  `VEHICLE_REGISTRATION` (state-code checked). Generic dates are still not covered.
- Cost: on the same machine, the gateway's added latency went from 0.54 ms to
  0.63 ms per 2 KB request (p50). The new rules run only in small windows
  around their keywords or anchors; a first version that scanned the whole
  text made detection 5× slower.

**After the fixes, same 100 messages (not blind any more), balanced policy:**

| | blind run | after fixes |
|---|---:|---:|
| original 13 types leaked | 22 of 145 (15.2%) | **7 of 145 (4.8%)** |
| all 22 covered types leaked | n/a | 11 of 181 (6.1%) |
| recall (95% CI) | 83.4% (77.3–89.5) | **92.8% (88.8–96.6)** |
| precision | 94.5% | 92.3% |

PAN recall went from 6.2% to 100%, and the new detectors caught 32 of 36
values (patient ID 90%, age 100%, date of birth 80%, policy 75%,
employee ID 67%, and DL, UAN, customer ID and vehicle 100%). Still leaking:
5 bank-account numbers (the change didn't reach the formats used), 4 generic
dates (no detector), and one each of phone, patient ID, date of birth, policy
and employee ID. Precision dropped a little because `PATIENT_ID` raises
false alarms (64% precision). UPI recall shows 66.7% with the model on
(100% with rules alone), because the model marks the name part of
`ravi.k@okaxis` as a PERSON. Those values are still hidden; they just get
the wrong label.

**Round 2: the set becomes a development set.** I then read the 100 messages
themselves. About half of the remaining "leaks" were labelling
inconsistencies, not detector misses, and were corrected in both directions
(12 changes, listed so they can be checked):
- "account ending 4521" (5 cases) and "ph 88xxxx2210" were marked, while
  "Aadhaar ending 7721" was not. Last-4 and masked numbers are the official
  safe format, so all of them are now unmarked.
- 5 patient IDs ("Patient ID HSP-22918", "UHID 119283" ...) and 2 ages were
  unmarked, while every other patient ID was marked. The detector caught them,
  and they counted as false alarms. They are now marked. Case numbers the
  author explicitly described as having no personal details stay unmarked.

Detector fixes from reading the misses: labels followed by "is" ("my employee
ID is EMP-2024-0091", "date of birth is ..."); a `DATE` detector for full
dates (dd/mm/yyyy, yyyy-mm-dd, "3 March 2026"; day and month range-checked);
a 12-digit number after "transaction", "ref", "UTR" or "order" is not an
Aadhaar (random numbers pass the Verhoeff check 1 time in 10); and
structurally validated matches (email, UPI, PAN, phone ...) win over an
overlapping model span, so the model can no longer relabel the name part of
`sanjay.kumar@okhdfcbank`. Rules-only result on the corrected development
set: every rule type at 100% recall. That is the set they were fixed on, so it
is optimistic by construction. The honest number comes from a fresh blind set.

**Final blind test: 41 new messages** (69 values, 14 messages with no personal
data), written after all the fixes above, scored once, mistakes never viewed:

| | first blind test | final blind test |
|---|---:|---:|
| original 13 types leaked | 22 of 145 (15.2%) | **0 of 52 (0%)** |
| all covered types leaked | n/a | 5 of 69 (7.2%), in 5 of 27 messages |
| recall (95% CI) | 83.4% (77.3–89.5) | **92.8% (87.5–98.2)** |
| precision | 94.5% | **97.0%** (balanced) / 95.5% (strict) |
| PERSON recall / precision | 97.9% / 94.0% | **100% / 100%** (balanced) |

The fixes to PAN, bank accounts, UPI and the merge logic carried over to new
text: no leaks among 52 values of the original types. With 0 of 52, the true
leak rate for those types is very likely below about 6% (the "rule of three":
3/52). **The context rules for the new types did not fully carry over.** All 5
leaks were 4 of 5 patient IDs and the only customer ID. Those rules look for
labels seen in the development set ("Patient ID", "UHID", "MRN"), and the new
messages phrased them differently. Rules written from one set's wording
overfit to it. The next step there is a generic "identifier after a label"
detector (any digit-bearing token after "id", "no.", "number", "#" in a
record-like context), or teaching the model these types, rather than more
keywords. The per-type counts are small (5 patient IDs, 1 customer ID).

A rules-only run of the same set (the ML service was accidentally off) gave
PERSON and ADDRESS recall 0. The gateway fails open, so names passed through
silently. `system_eval.py` now refuses to run unless the ML service answers,
and the gateway makes an outage visible: a banner on `/admin/dashboard`
("N requests went out without name and address redaction"), the
`pahara_ml_detector_up` and `pahara_ml_fail_open_requests_total` metrics, and
one log warning every 30 seconds instead of one per request.

## Data-flow control for AI agents

When an AI agent calls tools (send an email, post to Slack, call a CRM), the
risk is no longer only what the model sees. It is also where the agent
*sends* personal data. Pahara restores placeholders in tool-call arguments,
and because the model only ever sees placeholders, the gateway knows exactly
which kinds of personal data a tool call carries **before** restoring them. A
policy can therefore say where each kind may go:

```yaml
tool_rules:
  - tools: ["send_email", "*_email"]
    deny: [AADHAAR, PAN, PATIENT_ID, DATE_OF_BIRTH, BANK_ACCOUNT]
    unless_arg: {name: to, matches: "@sahyadribank\\.com$"}  # internal recipients are fine
    action: withhold     # the tool gets "[[AADHAAR_1]]" instead of the number
  - tools: ["post_to_slack", "send_whatsapp", "*_webhook"]
    deny: ["*"]
    action: block        # the whole reply is refused (403 data_flow_violation)
```

- The destination check uses the **restored** argument: the recipient address
  is itself redacted, so the rule sees the real `to` value. Every recipient in
  a list must match.
- It works for normal, streamed and **cached** replies (a cached tool call
  can't skip the rules). In a stream, tool-call arguments are held until the
  call is complete, checked, and sent in one piece. They are machine input, so
  holding them costs the user nothing.
- Every decision goes into the audit log (`"flows": [{"tool": "send_email",
  "types": ["AADHAAR"], "action": "withhold"}]`, never values) and the
  `X-Pahara-Flow` response header.
- Demo step 7 runs it offline: the mock model acts as an agent when offered a
  `send_email` tool.

## DPDP compliance pack

The DPDP Rules 2025 require processing logs to be kept for at least one year
to support breach investigation (Rule 6), then erased unless another law needs
longer (Rule 8(3)); these obligations apply from 13 May 2027.

- **Retention** (`compliance.retention_days`, default 365): usage rows,
  fingerprints and audit records older than this are erased daily. The audit
  log stays verifiable after erasure. The file restarts from a checkpoint
  holding the last erased record's hash, and the erasure is itself appended to
  the chain as a `retention_prune` record, so it can't be hidden later. Less
  than 365 days triggers a warning.
- **Compliance report** (`/admin/compliance/report`, printable; JSON at
  `/admin/compliance?days=30`): requests and personal data processed by type
  and team, outcomes, tool-call flow decisions, where data can go (providers
  and endpoints), the controls configured per policy, retention status,
  audit-chain integrity, detector outages (requests that went out without
  name/address redaction), and spikes. It contains no personal data.
- **Data-principal lookups** (`POST /admin/lookup {"type": "PAN", "value":
  "..."}`): "which requests involved my PAN?" Pahara stores keyed
  fingerprints (HMAC-SHA256 of a normalized value, so `abcpe1234f` and
  `ABCPE 1234 F` match), never the identifier. Only request ids, times and
  teams come back, and each lookup is itself audited. It is off unless
  `compliance.lookup_key_env` names a set secret. Ages and dates are not
  fingerprinted.
- **Spike alerts**: every five minutes, a team whose personal-data detections
  today reach 3× its 7-day daily average (and at least 20 more) is flagged on
  the dashboard and in the report, logged, and POSTed once to
  `compliance.alert_webhook`. That could be a leak in progress, a
  misconfigured app, or someone pasting a customer list.

The report describes technical controls and their records. It does not by
itself make an organisation compliant.

### Generic record identifiers

The final blind test showed that keyword rules miss patient and customer IDs
phrased differently. A generic detector now finds a digit-bearing value after
a record noun or a possessive, up to three words before a label ("the
patient's hospital number is 77812", "member no. M-22918", "his staff code
7781", "my membership number 4471-22"). The noun picks the type
(`PATIENT_ID`, `CUSTOMER_ID`, `EMPLOYEE_ID`, `POLICY_NUMBER`, else `OTHER_ID`).
Request and document numbers are excluded ("my order ID", "ticket number",
"application number", "case number", "transaction ID"). On the development
set it added **no false alarms** (the order, ticket and case numbers the author
left unmarked stay unmarked). Its recall on new phrasings is tested only with
examples written for the unit test, because both blind sets have been used. A
first version using a regex anchored on common words ("my", "your") made
detection 2.5× slower; the shipped version scans plain strings, and gateway
overhead stays around 0.5–0.7 ms per 2 KB request.

## Cost control

### A reply cache that holds no personal data

Most AI gateways cache on the raw request text. For customer-facing apps that
barely works: "Is PAN ABCPE1234F linked?" and "Is PAN BNZPM2501K linked?" are
different strings. Pahara caches **after** redaction, so both become
`Is PAN [[PAN_1]] linked?`, share one entry, and each customer gets **their own**
PAN restored into the cached reply. Because entries are stored in placeholder
form, the cache never contains personal data (`TestCacheEntriesHoldNoPersonalData`
checks the stored bytes).

Rules: only `temperature: 0` requests are cached (others expect varied
answers) unless `cache_nondeterministic: true`; entries are scoped per team
and policy; truncated replies are not stored; a policy can opt out with
`no_cache: true`. Streaming requests are captured into the cache and cache hits
are replayed as streams. Responses carry `X-Pahara-Cache: miss|exact|semantic`.

### Routing and failover

Ask for the virtual model `auto` and Pahara scores each request (input length,
code, multi-step reasoning words, conversation length) and sends it to the
route's cheap or strong model; the response says which in `X-Pahara-Model`
and `X-Pahara-Route-Score`. `X-Pahara-Route: strong|cheap` overrides it per
request. The scorer is a transparent heuristic (v1); it has not been checked
against answer quality, so start with a conservative threshold and review the
routed traffic.

Each model can list `fallbacks`. If its provider returns 5xx or 429, or the
network fails, before anything has been sent to the client, the next model
answers (streaming too). Client errors (4xx) are not retried. Per-key token
buckets (`requests_per_minute`, `tokens_per_minute`) return 429 with
`Retry-After`.

### Measured on a simulated workload

`go test ./internal/gateway -run SavingsReport -v` replays 3,000 support
requests: 55% FAQ, 30% the same questions carrying each customer's own
PAN/phone, 15% one-off questions.

| setup | LLM calls | cost vs baseline |
|---|---:|---:|
| strong model for everything (baseline) | 3,000 | 0% |
| + Pahara cache | 461 | −84.6% |
| auto routing only | 3,000 | −90.3% |
| auto routing + cache | 461 | −98.7% |

Cache hit rate: **54.4%** for a plain cache keyed on raw text, **84.6%** for
Pahara's redacted-key cache. That gap is the result I trust. The workload is
synthetic, so the absolute numbers depend entirely on how repetitive real
traffic is. The routing row is an upper bound: it is mostly the price ratio
between the two models on a mostly easy workload, and it does not measure
whether the cheap model's answers were good enough.

### Re-measured on real public data

The numbers above come from data I generated. Everything below uses free,
openly licensed real data (`eval/realdata/`, `ml/train_router.py`); the
datasets are downloaded from Hugging Face, not shipped in this repo.

**Routing: the heuristic was barely better than chance.**
[routellm/gpt4_dataset](https://huggingface.co/datasets/routellm/gpt4_dataset)
(Apache-2.0) has real user prompts (LMSYS-Chat, ShareGPT, Anthropic-HH ...)
with a cheap model's answer (Mixtral-8x7B) scored 1–5 by GPT-4. On the
10,000-prompt validation split the cheap model was good enough (score ≥ 4) on
86.5%. The job is to find the other 13.5%.

| router (10,000 held-out real prompts) | AUC | answered well at 20% sent to strong | random routing at 20% | cheap failures caught |
|---|---:|---:|---:|---:|
| heuristic v1 (length, code, reasoning words) | 0.557 | ≈ 89.8% | 89.0% | — |
| learned, TF-IDF + logistic regression (109k train prompts) | 0.766 | 93.2% | 89.2% | 49.4% |

The learned router was fitted and tuned on the train split only (no prompt
overlaps the validation split) and evaluated once. "Answered well" assumes
the strong model is always good enough, as RouteLLM does. The gateway now uses
the learned router (`learned: true`, served by the sidecar's `/route`) and falls
back to the heuristic if the sidecar is down (`X-Pahara-Route-Source`).

**Semantic cache: about 1–2% of reused answers would be wrong.**
[Banking77](https://huggingface.co/datasets/PolyAI/banking77) (CC-BY-4.0)
has 3,080 real online-banking questions in 77 fine-grained intents. They were
streamed in random order, and a reuse counted as wrong when the cached
question had a different intent.

| threshold | answers reused | different intent | with keyword guard |
|---|---:|---:|---:|
| 0.90 | 33.1% | 4.9% | 31.4% reused, 5.1% different |
| 0.93 | 20.7% | 4.2% | 19.9% reused, 4.2% different |
| 0.95 | 12.5% | 3.4% | 12.1% reused, 3.5% different |

A spot check of the "different intent" reuses found about a third are real
errors ("Why was my cash withdrawal declined?" vs "...*partly* declined",
"*can't* verify my identity" vs "*won't*"). The rest is label noise ("top ups"
vs "top-ups"). So the true wrong-answer rate is roughly 1–2%. On
[Bitext](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)'s
template-generated support queries (CDLA-Sharing) it looks far better (41%
reuse, 0.1% different intent at 0.95), but that data is much easier than real
customers. **The keyword guard, tuned on my own pairs, did not help on this
unseen real data.** Conclusion: the semantic cache stays off by default. The
exact cache, which is never wrong, is the one to use.

**Exact repeats in public datasets are rare** (0% in Banking77, 4.2% in
Bitext), because datasets are deduplicated. Production traffic is far more
repetitive, so the exact cache's real hit rate has to come from a pilot's logs.

### Semantic cache (experimental, off by default)

Reusing answers for *paraphrased* questions needs a sentence-embedding model
(`ml/serve.py --embed`, multilingual MiniLM). Measuring it first
(`ml/eval_semantic.py`, 25 paraphrase pairs and 26 near-misses) gave a
warning: embeddings score near-misses **higher** than real paraphrases.
"Is the branch open on Saturday?" vs "...Sunday?" scored 0.956 and
"activate" vs "deactivate" 0.940, while true paraphrases mostly scored
0.80–0.92. No similarity threshold is both useful and safe.

So a match must first pass exact guards: the same numbers, the same
placeholders, the same conversation before the question, and the same
**contrast keywords** (groups like weekdays, open/close, credit/debit,
NEFT/RTGS; `internal/cache/keywords.go`). Only then does similarity (≥ 0.90)
count. On the dev pairs that gives 7 of 25 paraphrases reused (28%) with 0 of 26
wrong answers. The keyword groups were written after seeing those
near-misses, so treat "0 wrong" as a dev-set number until checked on held-out
pairs. A wrong cached answer is worse than a paid call, so this layer stays
off by default.

### Dashboard

`/admin/dashboard` shows requests, spend, money saved by the cache, bill
reduction, cache hits, PII detections, blocked requests and latency, per day,
team and model, plus budget meters. The page holds no data. It asks for the
admin key, keeps it in the browser tab, and calls `GET /admin/stats?days=30`.
Every authenticated request (blocked and cached ones included) is recorded in
the ledger with its cache, route, outcome and saving.

## Streaming

Streamed replies are restored too. The hard part is that a placeholder can be
split across chunks (`"...call [[PHO"` + `"NE_1]] now"`). The restorer holds
back only a possible partial placeholder at the end of the buffer; a property
test splits replies at random points 2,000 times and checks the output is
always exact.

## Tamper-evident audit log

Each line records who called which model, what types of personal data were
found and what was done (counts only, never values), injection score, tokens,
cost and latency, plus the SHA-256 of the previous line. Editing, deleting or
reordering any record breaks the chain:

```bash
./bin/pahara verify-audit data/audit.jsonl
# OK: 1042 records, chain intact
# or: TAMPERED after 517 valid records: ... at line 518 (seq 518): content was modified
```

The server refuses to start if its audit log fails verification.

## Endpoints

| | |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible, streaming and non-streaming |
| `GET /v1/models` | models this key may use |
| `POST /v1/pahara/scan` | show what would be redacted/flagged for a text |
| `GET /admin/usage` | spend per team and model, budget status |
| `GET /admin/audit/verify` | verify the audit chain |
| `GET /admin/stats?days=30` | spend, savings, cache hits, outcomes per day/team/model |
| `GET /admin/dashboard` | cost and safety dashboard (asks for the admin key) |
| `GET /admin/compliance?days=30` | DPDP-oriented compliance report (JSON; no personal data) |
| `GET /admin/compliance/report` | printable compliance report (asks for the admin key) |
| `POST /admin/lookup` | data-principal lookup by keyed fingerprint (off unless configured) |
| `:9090/metrics` | Prometheus: requests, PII detections by type, tokens, cost, latency, overhead, cache hits, savings, fallbacks |

## Tests

`go test -race ./...` covers:
- every detector against valid and look-alike inputs (wrong check digits, long digit runs, missing context)
- redaction and restore round trips
- streaming restore under random chunk splits
- end-to-end flows against fake OpenAI and Anthropic servers, proving **raw personal data never reaches the provider** and that the client gets restored replies, in both streaming and non-streaming modes
- blocking, injection flag/block, hidden-character stripping, auth, model access and budgets
- audit completeness and detection of tampering or deletion
- cache: no upstream call on a hit, each customer's own data restored from a shared entry, no raw data stored, temperature/team/policy rules, streaming capture and replay, semantic hits and the number guard
- routing decisions and overrides, failover on 5xx (not on 4xx, streaming too), rate limits, admin stats

The official OpenAI Python SDK was also tested against the gateway, streaming
and non-streaming.

## Roadmap (12 weeks)

- [x] **Weeks 1–2, core gateway:** this release
- [x] **Weeks 3–4 (part 1), names and addresses:** data generator, training, service, gateway integration, probe evaluation
- [x] **Weeks 3–4 (part 2):** hand-written dev and blind test sets, full training runs, final exam, ONNX (int8 behind an accuracy gate)
- [x] **Weeks 5–6, cost control:** privacy-safe exact cache, experimental semantic cache, auto routing, failover, rate limits, dashboard
- [x] **Weeks 7–8, compliance and agents:** data-flow control for tool calls, retention with a verifiable audit chain, compliance report, fingerprint lookups, spike alerts, generic record identifiers
- [ ] **Still open from weeks 3–6:** Presidio comparison, prompt-injection classifier, routing checked against answer quality, held-out pairs for the semantic cache
- [ ] **Weeks 7–8, DPDP evidence:** processing records, breach-signal alerts, retention, exportable compliance report, admin UI
- [ ] **Weeks 9–10, production:** HA deployment, Helm chart, load tests, security review, SSO
- [ ] **Weeks 11–12, pilot:** deploy with 1–2 real teams, case study

Known gaps in this release: name/address detection needs the ML service (and
an independent benchmark); tool-calling requests to Anthropic models are not translated yet;
the injection detector is a heuristic first layer.

## Layout

```
cmd/pahara/          server + CLI (serve, new-key, verify-audit, scan)
internal/pii/        detectors, validators (Verhoeff, GSTIN, Luhn), redaction, streaming restore
internal/guard/      prompt-injection scanner, hidden-character stripping
internal/provider/   OpenAI-compatible, Anthropic (translated), mock
internal/gateway/    HTTP API, request pipeline, metrics
internal/audit/      hash-chained audit log
internal/usage/      SQLite usage ledger and budgets
internal/config/     YAML config
```
