"""Run an exported detector with ONNX Runtime (CPU). Same interface as model.Detector."""
from __future__ import annotations

import json
import os

import numpy as np

from spans import decode


class OnnxDetector:
    def __init__(self, path: str, prefer_int8: bool = False, threads: int = 0, max_len: int = 256, stride: int = 32,
                 force: bool = False):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        meta_path = os.path.join(path, "pahara.json")
        meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
        # int8 is used only if it passed the accuracy gate in export_onnx.py (or force=True for that check)
        int8_ok = force or meta.get("int8_ok", False)
        f = "model.int8.onnx" if prefer_int8 and int8_ok and os.path.exists(os.path.join(path, "model.int8.onnx")) else "model.onnx"
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(os.path.join(path, f), opts, providers=["CPUExecutionProvider"])
        self.inputs = [i.name for i in self.sess.get_inputs()]
        self.tok = AutoTokenizer.from_pretrained(path)
        self.file, self.device = f, "cpu (onnx " + ("int8" if "int8" in f else "fp32") + ")"
        self.max_len, self.stride = max_len, stride
        self.meta = meta

    def detect(self, text: str, min_score: float = 0.0, entity_threshold: float | None = None):
        from model import merge_windows

        if not text.strip():
            return []
        if entity_threshold is None:
            entity_threshold = self.meta.get("entity_threshold", 0.5)
        enc = self.tok(text, return_offsets_mapping=True, truncation=True, max_length=self.max_len,
                       stride=self.stride, return_overflowing_tokens=True, padding=True, return_tensors="np")
        offsets = enc["offset_mapping"].tolist()
        logits = self.sess.run(["logits"], {n: enc[n].astype(np.int64) for n in self.inputs})[0]
        e = np.exp(logits - logits.max(-1, keepdims=True))
        probs = e / e.sum(-1, keepdims=True)
        p_entity = 1 - probs[..., 0]
        ent_label = probs[..., 1:].argmax(-1) + 1
        use = p_entity >= entity_threshold
        pred = np.where(use, ent_label, 0)
        conf = np.where(use, p_entity, probs[..., 0])
        spans = []
        for w in range(len(offsets)):
            spans += decode([tuple(o) for o in offsets[w]], pred[w].tolist(), conf[w].tolist(), text)
        return merge_windows(spans, min_score)
