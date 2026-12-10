#!/usr/bin/env bash
# Round 3: LLM-written data + a stronger base model + threshold tuning.
# Run from the pahara folder: ./ml/run_round3.sh     (about 2-2.5 hours on an M-series Mac)
# Needs Ollama running with llama3.2 for the LLM data (skipped if not reachable).
set -euo pipefail
cd "$(dirname "$0")"

# 1. The round-2 blind set has been used once: it becomes development data now.
if [ -f testset/blind_testset.md ] && [ ! -f testset/blind_round2.md ]; then
  mv testset/blind_testset.md testset/blind_round2.md
  echo "moved the round-2 blind set to testset/blind_round2.md (now development data)"
fi
python testset/label.py export testset/my_testset.md testset/my_testset.jsonl
[ -f testset/blind_round2.md ] && python testset/label.py export testset/blind_round2.md testset/blind_round2.jsonl
cat testset/my_testset.jsonl $( [ -f testset/blind_round2.jsonl ] && echo testset/blind_round2.jsonl ) > testset/dev_all.jsonl
echo "development set: $(wc -l < testset/dev_all.jsonl) examples"

# 2. Data: templates + LLM-written messages
python datagen.py --out data --train 20000 --dev 1000 --test 1000
if curl -s -m 3 http://localhost:11434/v1/models > /dev/null; then
  python llmgen.py --out data/llm.jsonl --n 2000
else
  echo "Ollama not reachable: skipping LLM data (start it with: ollama serve)"
fi

# 3. Train two models on the same data; pick epochs on the hand-written dev set
python train.py --data data --extra data/llm.jsonl --dev-file testset/dev_all.jsonl \
  --base distilbert-base-multilingual-cased --out models/ner-v2-distil --epochs 2 --lr 5e-5
python train.py --data data --extra data/llm.jsonl --dev-file testset/dev_all.jsonl \
  --base google/muril-base-cased --out models/ner-v2-muril --epochs 2 --lr 3e-5 \
  --freeze-embeddings --batch 8 --accum 2

# 4. Threshold sweeps on the development set only
for m in models/ner-v2-distil models/ner-v2-muril; do
  echo; echo "== $m =="
  python evaluate.py --model $m --data testset/dev_all.jsonl --sweep
done
echo
echo "Next: pick the model + threshold with recall >= 0.95 and the best precision, e.g."
echo "  python ml/set_threshold.py ml/models/ner-v2-muril 0.3"
echo "Then write a FRESH blind set in ml/testset/blind_testset.md and run:"
echo "  python ml/testset/label.py export ml/testset/blind_testset.md ml/testset/blind_testset.jsonl"
echo "  python ml/evaluate.py --model ml/models/ner-v2-muril --data ml/testset/blind_testset.jsonl --errors 0"
