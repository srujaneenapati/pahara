#!/usr/bin/env bash
# Full training run on a Mac (Apple GPU via MPS), NVIDIA GPU, or CPU, auto-detected.
# About 20-60 min on an M-series MacBook. Run from the pahara folder: ./ml/run_mac.sh
set -euo pipefail
cd "$(dirname "$0")"
pip install -q -r requirements.txt
python datagen.py --out data --train 20000 --dev 1000 --test 1000
python train.py --data data --out models/ner-v1 --epochs 2 --batch 16
python evaluate.py --model models/ner-v1 --data testset/probe_offtemplate.jsonl --errors 20
if grep -q "](PERSON)\|](ADDRESS)" testset/my_testset.md 2>/dev/null; then
  python testset/label.py export testset/my_testset.md testset/my_testset.jsonl
  echo; echo "== development set (study the mistakes) =="
  python evaluate.py --model models/ner-v1 --data testset/my_testset.jsonl --errors 30
fi
if grep -q "](PERSON)\|](ADDRESS)" testset/blind_testset.md 2>/dev/null; then
  python testset/label.py export testset/blind_testset.md testset/blind_testset.jsonl
  echo; echo "== BLIND test set (scores only; do not tune on it) =="
  python evaluate.py --model models/ner-v1 --data testset/blind_testset.jsonl --errors 0
fi
echo
echo "Start the detector:  python ml/serve.py --model ml/models/ner-v1"
