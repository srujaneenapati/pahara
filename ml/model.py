"""Load a trained detector and run it on text of any length."""
from __future__ import annotations

import json
import os

import torch

from spans import LABELS, decode


def best_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Detector:
    def __init__(self, path: str, device: str = "auto", max_len: int = 256, stride: int = 32):
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.device = best_device() if device == "auto" else device
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForTokenClassification.from_pretrained(path).to(self.device).eval()
        self.max_len, self.stride = max_len, stride
        meta = os.path.join(path, "pahara.json")
        self.meta = json.load(open(meta)) if os.path.exists(meta) else {}

    @torch.no_grad()
    def detect(self, text: str, min_score: float = 0.0, entity_threshold: float | None = None):
        """Returns [[start, end, type, score]] with character offsets.

        entity_threshold is the recall knob: a word is tagged as an entity if
        the model's probability that it is NOT outside an entity is at least
        this value (0.5 is roughly the plain argmax). Lower = catch more names,
        at the cost of more false alarms."""
        if entity_threshold is None:
            entity_threshold = self.meta.get("entity_threshold", 0.5)
        if not text.strip():
            return []
        enc = self.tok(text, return_offsets_mapping=True, truncation=True, max_length=self.max_len,
                       stride=self.stride, return_overflowing_tokens=True, padding=True, return_tensors="pt")
        offsets = enc.pop("offset_mapping").tolist()
        enc.pop("overflow_to_sample_mapping", None)
        logits = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits
        probs = logits.softmax(-1)
        conf, pred = probs.max(-1)
        p_entity = 1 - probs[..., 0]                       # label 0 is "O"
        ent_conf, ent_label = probs[..., 1:].max(-1)
        use_entity = p_entity >= entity_threshold
        pred = torch.where(use_entity, ent_label + 1, torch.zeros_like(pred))
        conf = torch.where(use_entity, p_entity, probs[..., 0])
        spans = []
        for w in range(len(offsets)):
            spans += decode([tuple(o) for o in offsets[w]], pred[w].tolist(), conf[w].tolist(), text)
        return merge_windows(spans, min_score)


def merge_windows(spans, min_score):
    """Overlapping windows can report the same entity twice: keep the longest."""
    spans = sorted((s for s in spans if s[3] >= min_score), key=lambda s: (s[0], -(s[1] - s[0])))
    out = []
    for s in spans:
        if out and s[0] < out[-1][1] and s[2] == out[-1][2]:
            if s[1] > out[-1][1]:
                out[-1][1] = s[1]
            continue
        out.append(s)
    return out


__all__ = ["Detector", "LABELS", "best_device"]


class EnsembleDetector:
    """Union of several models: a span is reported if ANY model finds it.
    Raises recall (each model misses different names) at some cost in precision."""

    def __init__(self, paths=None, device: str = "auto", members=None):
        self.members = members if members is not None else [load_member(p, device) for p in paths]
        self.device = self.members[0].device
        self.meta = {"ensemble": [getattr(m, "path", "?") for m in self.members]}

    def detect(self, text: str, min_score: float = 0.0, entity_threshold: float | None = None):
        spans = []
        for m in self.members:
            spans += m.detect(text, min_score, entity_threshold)
        return union_spans(spans)


def union_spans(spans):
    """Merge overlapping spans of the same type into one (widest extent); when
    types conflict, keep the higher-scoring span."""
    spans = sorted(spans, key=lambda s: (s[0], -(s[1] - s[0])))
    out = []
    for s in spans:
        s = list(s)
        if out and s[0] < out[-1][1]:
            last = out[-1]
            if s[2] == last[2]:
                last[1] = max(last[1], s[1])
                last[3] = max(last[3], s[3])
            elif s[3] > last[3]:
                out[-1] = s
            continue
        out.append(s)
    return out


_CACHE: dict = {}


INT8 = False  # set by serve.py --int8: use gated int8 models where available


def load_member(path, device="auto"):
    """Load one model, once per process: ONNX if the folder has model.onnx
    (fp32 by default; int8 only with --int8 AND if it passed the accuracy
    gate), otherwise PyTorch."""
    key = (path, device, INT8)
    if key not in _CACHE:
        if os.path.exists(os.path.join(path, "model.onnx")):
            from onnx_detector import OnnxDetector
            _CACHE[key] = OnnxDetector(path, prefer_int8=INT8)
        else:
            _CACHE[key] = Detector(path, device=device)
        _CACHE[key].path = path
    return _CACHE[key]


def load_detector(paths, device="auto"):
    paths = [paths] if isinstance(paths, str) else list(paths)
    return load_member(paths[0], device) if len(paths) == 1 else EnsembleDetector(paths, device=device)
