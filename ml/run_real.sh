#!/usr/bin/env bash
# Real public data: measure the shipped model, retrain MuRIL with real names
# (Naamapadam: 5 Indian languages, CC0; Few-NERD: English Wikipedia, CC-BY-SA),
# then measure again on the same hand-labelled test sets.
# Run from the pahara folder:   caffeinate -d ./ml/run_real.sh      (about 4-5 hours: run it overnight)
set -euo pipefail
cd "$(dirname "$0")"

python -c "import huggingface_hub, pandas, pyarrow" 2>/dev/null || pip install -q huggingface_hub pandas pyarrow

echo "== 1. download the public datasets and build the test/train files"
python realdata.py fetch

TESTS="fewnerd_test naamapadam_hi_test naamapadam_bn_test naamapadam_mr_test naamapadam_ta_test naamapadam_te_test"
OLD="models/ner-v3-muril"
NEW="models/ner-v4-muril-real"
mkdir -p results

measure() {   # $1 = model folder(s), $2 = output name
  out="results/real_$2.txt"
  : > "$out"
  for t in $TESTS; do
    python realdata.py eval --model $1 --data data/real/$t.jsonl --threshold 0.4 --errors 0 2>/dev/null \
      | grep -E "sentences|PERSON" | tee -a "$out"
  done
  echo "-- your hand-written development set (English must not get worse)" | tee -a "$out"
  python evaluate.py --model $1 --data testset/dev_all.jsonl --threshold 0.4 --errors 0 2>/dev/null \
    | grep -v Loading | tee -a "$out"
}

echo; echo "== 2. the shipped model on real data (before)"
measure "$OLD" before

echo; echo "== 3. retrain MuRIL: synthetic + LLM data + real names, best epoch chosen on your dev set"
EXTRA=""
for f in data/llm.jsonl data/llm_names.jsonl; do [ -f "$f" ] && EXTRA="$EXTRA $f"; done
python train.py --data data --extra $EXTRA data/real/train_naamapadam5.jsonl data/real/train_fewnerd.jsonl \
  --extra-repeat 1 --dev-file testset/dev_all.jsonl \
  --base google/muril-base-cased --out "$NEW" --epochs 2 --lr 3e-5 --freeze-embeddings --batch 8 --accum 2

echo; echo "== 4. the retrained model on the same tests (after)"
measure "$NEW" after

echo
echo "Done. Results written to ml/results/real_before.txt and ml/results/real_after.txt"
echo "The real test sets were never used for training or for choosing the epoch."
