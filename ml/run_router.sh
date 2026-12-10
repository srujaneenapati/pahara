#!/usr/bin/env bash
# Train the learned router on real prompts (routellm/gpt4_dataset, Apache-2.0) and save it to ml/models/router.
# Run from the pahara folder:   ./ml/run_router.sh        (about 5-10 minutes)
set -euo pipefail
cd "$(dirname "$0")"
python -c "import sklearn, joblib, huggingface_hub" 2>/dev/null || pip install -q scikit-learn joblib huggingface_hub
python - <<'PY'
from huggingface_hub import hf_hub_download
for f in ["train.jsonl", "valid.jsonl", "LICENSE"]:
    hf_hub_download("routellm/gpt4_dataset", f, repo_type="dataset", local_dir="data/real_src/gpt4_dataset")
PY
python train_router.py --data data/real_src/gpt4_dataset --features tfidf --out models/router
echo
echo "Saved ml/models/router. To use it, start the ML service with:  python ml/serve.py --router ml/models/router  (plus your --mode flags)"
echo "and set  learned: true  on the route in pahara.yaml."
