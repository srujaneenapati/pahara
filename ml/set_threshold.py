"""Store the chosen entity threshold (recall knob) in a trained model's metadata.

    python ml/set_threshold.py ml/models/ner-v2-muril 0.3
"""
import json
import os
import sys

path, th = sys.argv[1], float(sys.argv[2])
meta_path = os.path.join(path, "pahara.json")
meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
meta["entity_threshold"] = th
json.dump(meta, open(meta_path, "w"), indent=2)
print(f"{path}: entity_threshold = {th}")
