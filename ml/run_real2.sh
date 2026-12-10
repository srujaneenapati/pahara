#!/usr/bin/env bash
# Round 2 on real data: same as run_real.sh, but place names in the public data
# are IGNORED in training instead of taught as "not an entity" (v4 lost address
# recall on the dev set: 97.8% -> 91.3%). Compares v3 (shipped), v4 and v5.
# Run from the pahara folder:   caffeinate -d ./ml/run_real2.sh      (about 1.5-2 hours)
set -euo pipefail
cd "$(dirname "$0")"

echo "== 1. build the training files with places marked IGNORE (test files are unchanged)"
python realdata.py fetch --ignore-places

TESTS="fewnerd_test naamapadam_hi_test naamapadam_bn_test naamapadam_mr_test naamapadam_ta_test naamapadam_te_test"
NEW="models/ner-v5-muril-real"
mkdir -p results

measure() {   # $1 = model folder(s), $2 = output name
  out="results/real_$2.txt"
  : > "$out"
  for t in $TESTS; do
    python realdata.py eval --model $1 --data data/real/$t.jsonl --threshold 0.4 --errors 0 2>/dev/null \
      | grep -E "sentences|PERSON overlap" | tee -a "$out"
  done
  echo "-- your hand-written development set" | tee -a "$out"
  python evaluate.py --model $1 --data testset/dev_all.jsonl --threshold 0.4 --errors 0 2>/dev/null \
    | grep -v Loading | tee -a "$out"
}

echo; echo "== 2. retrain MuRIL (v5)"
EXTRA=""
for f in data/llm.jsonl data/llm_names.jsonl; do [ -f "$f" ] && EXTRA="$EXTRA $f"; done
python train.py --data data --extra $EXTRA data/real/train_naamapadam5_ignplaces.jsonl data/real/train_fewnerd_ignplaces.jsonl \
  --extra-repeat 1 --dev-file testset/dev_all.jsonl \
  --base google/muril-base-cased --out "$NEW" --epochs 2 --lr 3e-5 --freeze-embeddings --batch 8 --accum 2

echo; echo "== 3. v5 on the same tests"
measure "$NEW" v5

echo; echo "== 4. high-recall combination candidates (dev set only)"
for cfg in "models/ner-v4-muril-real models/ner-v3-muril" "$NEW models/ner-v3-muril"; do
  echo "-- $cfg"
  python evaluate.py --model $cfg --data testset/dev_all.jsonl --threshold 0.4 --errors 0 2>/dev/null | grep -v Loading
done | tee results/real_combos.txt

echo
echo "Done. Results written to ml/results/real_v5.txt and ml/results/real_combos.txt"
