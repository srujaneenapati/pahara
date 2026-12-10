# Pahara ML detector: names and addresses

Patterns can find a PAN or a phone number, but not "Venkata Ramana Murthy"
or "Flat 12, Lotus Apartments, Anna Nagar, Chennai". This folder trains a
small transformer (DistilBERT, multilingual, 6 layers) to tag **PERSON** and
**ADDRESS** spans in Indian business text, and serves it to the gateway.

```
datagen.py   synthetic training data (regional names, address formats, code-mixed chat, hard negatives)
train.py     fine-tuning (Apple GPU / NVIDIA / CPU auto-detected)
evaluate.py  precision/recall/F1, optional spaCy / Presidio baselines, error printout
embed.py     sentence embeddings for the gateway's semantic cache (multilingual MiniLM)
eval_semantic.py  picks the semantic-cache threshold: paraphrases vs near-misses
serve.py     HTTP service for the gateway (POST /detect, byte offsets)
testset/     labelling guide + tool for the hand-written test set
```

## Round 3: LLM-written data, MuRIL, threshold tuning

```bash
ollama serve &              # if not already running; needs: ollama pull llama3.2
caffeinate -d ./ml/run_round3.sh     # about 2.5-3 hours: good to run overnight
```

- `llmgen.py`: your local Llama writes free-form messages around names and
  addresses *we* choose, so labels stay exact; messages with refusals, missing
  entities or extra names are rejected. Resumable: Ctrl-C and rerun to continue.
- Trains DistilBERT and **MuRIL** (Google's BERT for Indian languages and
  transliterated text) on the same data. MuRIL's 197K-word vocabulary makes it
  memory-hungry, so its embedding table is frozen and batches use gradient
  accumulation (an unfrozen MuRIL run used over 6 GB and was killed).
- Picks each model's best epoch on the hand-written development set and sweeps
  the **entity threshold** (the recall knob) on it.
- Target: recall >= 95% on ordinary text, >= 90% on hard text, measured on a
  **fresh** blind set written after this round.

## Shipping: modes, ONNX int8, Docker

```bash
./ml/ship_mac.sh                     # export both MuRIL models to ONNX + int8, benchmark on dev data
docker compose -f docker-compose.yml -f docker-compose.ml.yml up -d --build
```

- **Named modes** in one service, sharing loaded models:
  `serve.py --mode balanced=PATH@0.4 --mode high_recall=PATH1,PATH2@0.4`.
  Shipped since the real-data round: balanced = `ner-v4-muril-real`, high recall =
  `ner-v4-muril-real` + `ner-v3-muril` (see "Name detection on real data" in the main README).
  Each gateway policy picks one with `ml_mode` (default: the service's first mode).
- **ONNX + int8** (`export_onnx.py`, `onnx_detector.py`, `bench_backends.py`).
  MuRIL round 4 on the 174-example development set (M-series MacBook Air, CPU):

  | Backend | ms/message | Size | Precision | Recall | F1 overlap |
  |---|---|---|---|---|---|
  | PyTorch fp32 | 19.6 | 904 MB | 0.878 | 0.924 | 0.900 |
  | **ONNX fp32 (default)** | **6.6** | 904 MB | 0.878 | 0.924 | 0.900 |
  | ONNX int8, default quantisation settings | 4.2 | 227 MB | 0.889 | **0.071** | 0.132 |
  | ONNX int8, MatMul-only per-channel (`--int8`) | 4.3 | 662 MB | 0.879 | 0.907 | 0.893 |

  **Default int8 quantisation destroyed MuRIL:** it also quantised the 197K-row
  embedding table with a single scale, and recall collapsed from 92% to 7%
  (it had looked fine on DistilBERT). The export now quantises only matrix
  multiplications, per output channel, behind an **accuracy gate** on labelled
  dev data. Even fixed, int8 costs 1.7 points of recall for 2.3 ms, a bad trade
  for a privacy product, so **ONNX fp32 is the default** and int8 is opt-in
  (`serve.py --int8`, and only if the gate accepted it). Before these fixes the
  service preferred int8 automatically, so the broken model would have
  shipped silently.
- Export pitfall worth knowing: the legacy `torch.onnx.export` leaves the model
  in training mode, so any reference output computed afterwards has dropout
  switched on. The export script computes its reference before exporting and
  checks that ONNX matches PyTorch (max logit difference ~6e-6).
- `ml/Dockerfile` serves mounted models; `docker-compose.ml.yml` adds it next
  to the gateway with a health check and `deploy/pahara-ml.yaml` (default
  policy: balanced mode; strict policy: high-recall mode).

## Round 4: targeted names data, combined models, honorific rules

```bash
caffeinate -d ./ml/run_round4.sh     # about 2.5 hours
```

- `llmgen.py --focus names`: Llama writes messages around the names the model
  still misses: names that are ordinary words ("Hope", "Sunny"), lower-case
  chat, code-mixed text, names followed by honorifics ("garu", "ji", "didi").
  Examples where a word-name starts a sentence ("Hope it reaches…") are
  dropped as ambiguous.
- MuRIL trained for 3 epochs on everything.
- **Model combination** (`--model A B`): a span counts if either model finds it.
- **Honorific rules** (`--rules`, `rules.py`): a word next to "Mr/Smt/Dr/Sri" or
  "garu/ji/madam/anna/didi" is tagged as a name, with guards for organisations
  ("Dr. Reddy's Laboratories", "Sri Balaji Stores") and form field labels.
- Everything is compared on the 174-example development set; one final
  100-example exam is written after all tuning.

Serve a combination with rules:

```bash
python ml/serve.py --model ml/models/ner-v3-muril ml/models/ner-v2-distil --rules
```

## Quick start (Mac)

```bash
./ml/run_mac.sh                                   # generate data, train, evaluate
python ml/serve.py --model ml/models/ner-v1       # serve on 127.0.0.1:8090
```

Then in `pahara.yaml`:

```yaml
ml_detector:
  url: http://127.0.0.1:8090
  timeout_ms: 500
  fail_open: true        # if the model service is down: continue with patterns only (true) or block (false)
policies:
  default:
    ml: true             # turn on per policy
```

## Design decisions

- **One label per word.** Only the first word piece of each word is labelled
  and predicted; the other pieces follow it. The first version labelled every
  piece and produced half-word spans like `nti` (from "Jayanti").
- **Held-out names.** The synthetic test split uses first and last names that
  never appear in training, so its score measures generalisation to new names.
- **Hard negatives.** About 20% of examples contain no personal data but look
  like they might: company names containing a person's name ("Dr. Reddy's
  Laboratories"), places and festivals named after people ("Rahul Dravid
  Stadium", "Gandhi Jayanti"), city-only mentions ("our Pune office").
- **Titles stay outside the span** (`Dr. [Anil Kumar]`), while name-internal
  prefixes stay inside (`[Sk. Abdul Kalam]`, `[Md. Irfan]`).
- **Byte offsets.** The service returns UTF-8 byte offsets because the Go
  gateway indexes by byte; Python indexes by character, and the two differ for
  Hindi, Telugu or even the ₹ sign.
- **Fail-open or fail-closed** is a deployment decision, not a code one.

## Results

See the "ML detector" section of the main README.

## Embeddings for the semantic cache

`python serve.py --embed` (alone or next to `--mode ...`) adds
`POST /embed {"texts": [...]}`, which returns unit vectors (384-d,
paraphrase-multilingual-MiniLM-L12-v2, about 30 ms per question on CPU). The
gateway only ever sends redacted text. Run `python eval_semantic.py` before
turning the semantic cache on. It shows why similarity alone is unsafe
(Saturday vs Sunday scores 0.956) and how the gateway's guards change that.
See "Semantic cache" in the main README.

## Real public data

`python realdata.py fetch` downloads Few-NERD and Naamapadam (5 Indian
languages) and builds the exact test and train files used in the main README
(fixed seeds). `python realdata.py eval --model M --data data/real/X.jsonl`
reports PERSON precision, recall and F1 with 95% bootstrap intervals.
`run_real.sh` does the whole before/after comparison on the Mac (overnight).
`run_router.sh` trains the learned router on routellm/gpt4_dataset.
