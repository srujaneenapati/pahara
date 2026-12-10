"""HTTP service that runs the name/address models for the gateway.

    # one process, two named modes sharing the same loaded models
    python ml/serve.py --mode balanced=ml/models/ner-v3-muril@0.4 \
                       --mode high_recall=ml/models/ner-v3-muril,ml/models/ner-v2-muril@0.3
    # or a single model
    python ml/serve.py --model ml/models/ner-v3-muril --threshold 0.4

POST /detect {"text": "...", "mode": "balanced"}     (mode optional: default is the first one)
  -> {"entities": [{"type": "PERSON", "start": 10, "end": 27, "score": 0.98}], "mode": "balanced", "ms": 8.1}
Offsets are UTF-8 BYTE offsets, because the Go gateway indexes strings by byte;
Python indexes by character, and the two differ for Hindi, Telugu or the ₹ sign.
GET /healthz -> modes, models and devices
"""
from __future__ import annotations

import argparse
import os
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from model import EnsembleDetector, load_member


def char_to_byte_offsets(text: str):
    """Map each character index (0..len) to its UTF-8 byte offset."""
    if text.isascii():
        return None
    out, b = [0] * (len(text) + 1), 0
    for i, ch in enumerate(text):
        out[i] = b
        b += len(ch.encode("utf-8"))
    out[len(text)] = b
    return out


class Mode:
    def __init__(self, name, paths, threshold, device, rules=False):
        members = [load_member(p, device) for p in paths]
        self.det = members[0] if len(members) == 1 else EnsembleDetector(members=members)
        self.name, self.paths, self.threshold, self.rules = name, paths, threshold, rules

    def detect(self, text, threshold=None):
        th = threshold if threshold is not None else self.threshold
        spans = self.det.detect(text, entity_threshold=th)
        if self.rules:
            import rules
            spans = rules.apply(text, spans)
        return spans

    def info(self):
        members = getattr(self.det, "members", [self.det])
        return {"models": self.paths, "threshold": self.threshold, "rules": self.rules,
                "backend": [getattr(m, "device", "?") for m in members]}


def parse_mode(spec):
    """'name=path1,path2@0.3' -> (name, [paths], threshold)"""
    name, rest = spec.split("=", 1)
    th = None
    if "@" in rest:
        rest, th = rest.rsplit("@", 1)
        th = float(th)
    return name, [p for p in rest.split(",") if p], th


HOME = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Pahara ML sidecar</title>
<style>body{font:15px/1.5 system-ui,sans-serif;max-width:720px;margin:40px auto;padding:0 20px}code,pre{background:#f2f2f0;padding:2px 5px;border-radius:4px}pre{padding:12px;overflow:auto}</style></head>
<body><h1>Pahara ML sidecar is running</h1>
<p>This service is called by the Pahara gateway; there is nothing to click here. Endpoints:</p>
<ul><li><code>GET /healthz</code>: loaded modes and models</li>
<li><code>POST /detect</code> <code>{"text": "...", "mode": "default"}</code>: names and addresses (byte offsets)</li>
<li><code>POST /route</code> <code>{"text": "..."}</code>: probability that a cheap model's answer will not be good enough (if started with <code>--router</code>)</li>
<li><code>POST /embed</code> <code>{"texts": ["..."]}</code>: unit vectors for the semantic cache (if started with <code>--embed</code>)</li></ul>
<pre>curl -s localhost:8090/detect -d '{"text":"Ravi Kumar, Flat 2, MG Road, Pune"}'</pre></body></html>"""


class LearnedRouter:
    """Predicts P(the cheap model's answer will NOT be good enough) from the
    prompt (see train_router.py). Two kinds: "tfidf" (word + character
    n-grams, logistic regression; needs only scikit-learn) and "embed"
    (logistic regression over the --embed sentence vector)."""

    def __init__(self, path, embedder):
        m = json.load(open(os.path.join(path, "router.json")))
        self.m, self.kind = m, m.get("kind", "embed")
        if self.kind == "tfidf":
            import joblib
            self.pipe = joblib.load(os.path.join(path, "router.joblib"))
        else:
            if embedder is None or embedder.name != m["embed_model"]:
                raise SystemExit(f"this router needs --embed with the same model ({m['embed_model']})")
            self.emb, self.coef = embedder, m["coef"]

    def predict(self, text):
        import math
        text = text[: self.m.get("max_chars", 2000)]
        if self.kind == "tfidf":
            from scipy.sparse import hstack
            x = hstack([self.pipe["word"].transform([text]), self.pipe["char"].transform([text])]).tocsr()
            return float(self.pipe["model"].predict_proba(x)[0, 1])
        v = self.emb.embed([text])[0] + [math.log1p(len(text)), text.count("\n") / 10]
        z = self.m["intercept"] + sum(a * b for a, b in zip(self.coef, v))
        return 1 / (1 + math.exp(-z))

    def info(self):
        return {"kind": self.kind, "valid_auc": self.m.get("valid_auc"), "share_thresholds": self.m.get("share_thresholds")}


def make_handler(modes: dict, default: str, lock: threading.Lock, max_chars: int, embedder=None, router=None):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            pass

        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/healthz":
                self._json(200, {"ok": True, "default_mode": default, "modes": {k: m.info() for k, m in modes.items()},
                                 "embed": embedder.info() if embedder else None,
                                 "router": router.info() if router else None})
            elif self.path in ("/", "/index.html"):
                body = HOME.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self._json(404, {"error": "not found; try GET / for the list of endpoints"})

        def do_POST(self):
            if self.path == "/embed":
                return self._embed()
            if self.path == "/route":
                return self._route()
            if self.path != "/detect":
                return self._json(404, {"error": "not found; try GET / for the list of endpoints"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n))
                text = req["text"]
            except Exception:
                return self._json(400, {"error": "body must be {\"text\": \"...\"}"})
            mode = req.get("mode") or default
            if mode not in modes:
                return self._json(400, {"error": f"unknown mode {mode!r}; available: {sorted(modes)}"})
            if len(text) > max_chars:
                return self._json(413, {"error": f"text longer than {max_chars} characters"})
            t0 = time.perf_counter()
            with lock:  # one inference at a time; each model already uses all cores
                spans = modes[mode].detect(text, req.get("entity_threshold"))
            conv = char_to_byte_offsets(text)
            ents = [{"type": t, "start": conv[s] if conv else s, "end": conv[e] if conv else e, "score": round(sc, 4)}
                    for s, e, t, sc in spans]
            self._json(200, {"entities": ents, "mode": mode, "ms": round((time.perf_counter() - t0) * 1000, 2)})

        def _route(self):
            if router is None:
                return self._json(404, {"error": "router is off; start serve.py with --embed --router DIR"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                text = json.loads(self.rfile.read(n))["text"]
                assert isinstance(text, str)
            except Exception:
                return self._json(400, {"error": "body must be {\"text\": \"...\"}"})
            t0 = time.perf_counter()
            with lock:
                p = router.predict(text)
            self._json(200, {"p_cheap_fails": round(p, 5), "ms": round((time.perf_counter() - t0) * 1000, 2)})

        def _embed(self):
            if embedder is None:
                return self._json(404, {"error": "embeddings are off; start serve.py with --embed"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                texts = json.loads(self.rfile.read(n))["texts"]
                assert isinstance(texts, list) and all(isinstance(t, str) for t in texts) and 0 < len(texts) <= 64
            except Exception:
                return self._json(400, {"error": "body must be {\"texts\": [\"...\"]} with 1-64 strings"})
            if sum(len(t) for t in texts) > max_chars:
                return self._json(413, {"error": f"texts longer than {max_chars} characters"})
            t0 = time.perf_counter()
            with lock:
                vecs = embedder.embed(texts)
            self._json(200, {"vectors": [[round(x, 6) for x in v] for v in vecs],
                             "ms": round((time.perf_counter() - t0) * 1000, 2)})
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", action="append", default=[], help="name=path1[,path2]@threshold (repeatable)")
    ap.add_argument("--model", nargs="+", help="shortcut for a single 'default' mode")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--rules", action="store_true", help="add the honorific rules to every mode")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--int8", action="store_true",
                    help="use int8 ONNX models where they passed the accuracy gate (faster, slightly lower recall)")
    ap.add_argument("--max-chars", type=int, default=200_000)
    ap.add_argument("--router", default=None, metavar="DIR",
                    help="serve POST /route with the learned router in DIR (an embed-kind router also needs --embed)")
    ap.add_argument("--embed", nargs="?", const="default", default=None, metavar="MODEL",
                    help="also serve POST /embed for the semantic cache (default model: multilingual MiniLM)")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.int8:
        import model
        model.INT8 = True
    specs = [parse_mode(m) for m in a.mode]
    if a.model:
        specs.insert(0, ("default", a.model, a.threshold))
    if not specs and not a.embed and not a.router:
        ap.error("give at least one --mode or --model (or --embed / --router)")
    modes = {}
    for name, paths, th in specs:
        modes[name] = Mode(name, paths, th, a.device, a.rules)
        modes[name].detect("warm up the model, Ravi Kumar, Flat 2, MG Road, Pune")
    default = specs[0][0] if specs else None
    embedder = None
    if a.embed:
        from embed import DEFAULT_MODEL, Embedder
        embedder = Embedder(DEFAULT_MODEL if a.embed == "default" else a.embed)
        embedder.embed(["warm up"])
        print(f"embeddings: {embedder.info()}", flush=True)
    router = None
    if a.router:
        router = LearnedRouter(a.router, embedder)
        print(f"learned router: {router.info()}", flush=True)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(modes, default, threading.Lock(), a.max_chars,
                                                             embedder, router))
    for name, m in modes.items():
        print(f"mode {name!r}: {m.info()}" + ("  (default)" if name == default else ""), flush=True)
    print(f"pahara ML detector on http://{a.host}:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
