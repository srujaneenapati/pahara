#!/usr/bin/env bash
# Round 4: targeted LLM data for hard names, MuRIL for 3 epochs, model combination + honorific rules.
# Run from the pahara folder: caffeinate -d ./ml/run_round4.sh     (about 2.5 hours; good overnight)
set -euo pipefail
cd "$(dirname "$0")"

# 1. The round-3 blind set has been used: it joins the development data.
if [ -f testset/blind_testset.md ] && [ ! -f testset/blind_round3.md ]; then
  mv testset/blind_testset.md testset/blind_round3.md
  rm -f testset/blind_testset.jsonl
  echo "moved the round-3 blind set to testset/blind_round3.md (now development data)"
fi
: > testset/dev_all.jsonl
for f in my_testset blind_round2 blind_round3; do
  if [ -f testset/$f.md ]; then
    python testset/label.py export testset/$f.md testset/$f.jsonl --allow-warnings > /dev/null
    cat testset/$f.jsonl >> testset/dev_all.jsonl
  fi
done
echo "development set: $(wc -l < testset/dev_all.jsonl) examples"

# 2. Targeted LLM data for the names that still slip through
if curl -s -m 3 http://localhost:11434/v1/models > /dev/null; then
  python llmgen.py --focus names --out data/llm_names.jsonl --n 1500 --seed 404
else
  echo "Ollama not reachable: skipping new LLM data (start it with: ollama serve)"
fi

# 3. MuRIL, 3 epochs, all data; best epoch chosen on the hand-written dev set
python train.py --data data --extra data/llm.jsonl data/llm_names.jsonl --dev-file testset/dev_all.jsonl \
  --base google/muril-base-cased --out models/ner-v3-muril --epochs 3 --lr 3e-5 \
  --freeze-embeddings --batch 8 --accum 2

# 4. Compare on the development set only
for cfg in "models/ner-v2-muril" "models/ner-v3-muril" "models/ner-v3-muril --rules" \
           "models/ner-v3-muril models/ner-v2-muril --rules" "models/ner-v3-muril models/ner-v2-distil --rules"; do
  echo; python evaluate.py --model $cfg --data testset/dev_all.jsonl --sweep 2>/dev/null | grep -v "Loading"
done
echo
echo "Pick the configuration with recall >= 0.95 and the best precision on DEV."
echo "The final 100-example exam comes after all tuning is finished."
