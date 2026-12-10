"""Compare PyTorch, ONNX fp32 and ONNX int8 on speed and accuracy.

    python ml/bench_backends.py --torch ml/models/ner-v3-muril --onnx ml/models/ner-v3-muril-onnx \
        --data ml/testset/dev_all.jsonl --threshold 0.4
"""
import argparse
import json
import os
import time

import torch

from model import Detector
from onnx_detector import OnnxDetector
from spans import score


def run(det, rows, th):
    det.detect("warm up Ravi Kumar, Flat 2, MG Road")
    t0 = time.perf_counter()
    preds = [det.detect(r["text"], entity_threshold=th) for r in rows]
    ms = (time.perf_counter() - t0) * 1000 / len(rows)
    res = score([r["spans"] for r in rows], preds)
    return ms, res["overlap"]["ALL"], res["strict"]["ALL"][2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--torch", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    rows = [json.loads(l) for l in open(a.data)]
    size = lambda p: os.path.getsize(p) / 2**20  # noqa: E731
    backends = [("PyTorch fp32 (CPU)", Detector(a.torch, device="cpu"), sum(
                    os.path.getsize(os.path.join(a.torch, f)) for f in os.listdir(a.torch) if f.endswith((".safetensors", ".bin"))) / 2**20),
                ("ONNX fp32", OnnxDetector(a.onnx, prefer_int8=False, threads=a.threads), size(os.path.join(a.onnx, "model.onnx")))]
    if os.path.exists(os.path.join(a.onnx, "model.int8.onnx")):
        q = OnnxDetector(a.onnx, prefer_int8=True, threads=a.threads, force=True)  # measure int8 even if the gate rejected it
        backends.append(("ONNX int8" + ("" if q.meta.get("int8_ok") else " (rejected by gate)"), q,
                         size(os.path.join(a.onnx, "model.int8.onnx"))))
    print(f"{len(rows)} examples from {a.data}, threshold {a.threshold}")
    print(f"| Backend | ms/example | size (MB) | precision | recall | F1 overlap | F1 exact |")
    print(f"|---|---|---|---|---|---|---|")
    for name, det, mb in backends:
        ms, (p, r, f), fs = run(det, rows, a.threshold)
        print(f"| {name} | {ms:.1f} | {mb:.0f} | {p:.3f} | {r:.3f} | {f:.3f} | {fs:.3f} |", flush=True)


if __name__ == "__main__":
    main()
