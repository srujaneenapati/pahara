#!/usr/bin/env bash
# Export the shipped MuRIL models to ONNX (fp32 + int8) and compare speed/accuracy on DEV data.
# Since the real-data round: balanced = v4 (trained with real names), high recall = v4 + v3.
# Run from the pahara folder: ./ml/ship_mac.sh      (about 10 minutes)
set -euo pipefail
cd "$(dirname "$0")"
pip install -q onnx onnxruntime
for m in ner-v4-muril-real ner-v3-muril; do
  rm -f models/$m-onnx/model.int8.onnx
  # --int8-only reuses an existing fp32 export; the gate checks int8 against labelled dev data
  python export_onnx.py --model models/$m --out models/$m-onnx --int8 --int8-only --check-data testset/dev_all.jsonl
done
python bench_backends.py --torch models/ner-v4-muril-real --onnx models/ner-v4-muril-real-onnx \
  --data testset/dev_all.jsonl --threshold 0.4
echo
echo "Run both modes locally:"
echo "  python ml/serve.py --mode balanced=ml/models/ner-v4-muril-real-onnx@0.4 --mode high_recall=ml/models/ner-v4-muril-real-onnx,ml/models/ner-v3-muril-onnx@0.4"
echo "Or with Docker:"
echo "  docker compose -f docker-compose.yml -f docker-compose.ml.yml up -d --build"
