"""Evaluate the name/address detector on a labelled JSONL file, optionally
against baselines, and print the mistakes for error analysis.

    python ml/evaluate.py --model ml/models/ner-v1 --data ml/testset/my_testset.jsonl
    python ml/evaluate.py --model ml/models/ner-v1 --data ml/data/test.jsonl --baselines spacy presidio

Baselines (optional installs):
  spacy     pip install spacy && python -m spacy download en_core_web_sm
            PERSON -> PERSON; adjacent GPE/LOC/FAC (+ numbers between them) -> ADDRESS
  presidio  pip install presidio-analyzer && python -m spacy download en_core_web_lg
            PERSON -> PERSON; LOCATION -> ADDRESS
"""
from __future__ import annotations

import argparse
import json
import time

from spans import format_scores, score


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def merge_adjacent(spans, text, gap_chars=" ,-0123456789/#."):
    """Join same-type spans separated only by punctuation/numbers (for baselines
    that tag "Madhapur", "Hyderabad" separately instead of one address)."""
    spans = sorted(spans)
    out = []
    for s in spans:
        if out and out[-1][2] == s[2] and all(c in gap_chars for c in text[out[-1][1]:s[0]]):
            out[-1][1] = s[1]
        else:
            out.append(list(s))
    return out


def spacy_baseline():
    import spacy

    nlp = spacy.load("en_core_web_sm")

    def run(text):
        doc = nlp(text)
        sp = []
        for e in doc.ents:
            if e.label_ == "PERSON":
                sp.append([e.start_char, e.end_char, "PERSON", 1.0])
            elif e.label_ in ("GPE", "LOC", "FAC"):
                sp.append([e.start_char, e.end_char, "ADDRESS", 1.0])
        return merge_adjacent(sp, text)
    return run


def presidio_baseline():
    from presidio_analyzer import AnalyzerEngine

    eng = AnalyzerEngine()

    def run(text):
        sp = []
        for r in eng.analyze(text=text, language="en", entities=["PERSON", "LOCATION"]):
            sp.append([r.start, r.end, "PERSON" if r.entity_type == "PERSON" else "ADDRESS", r.score])
        return merge_adjacent(sp, text)
    return run


def show_errors(rows, preds, n=15):
    shown = 0
    for r, p in zip(rows, preds):
        gold = {(s, e, t) for s, e, t in r["spans"]}
        pred = {(s, e, t) for s, e, t, *_ in p}
        if gold == pred:
            continue
        t = r["text"]
        missed = [f"{t[s:e]!r}({ty})" for s, e, ty in sorted(gold - pred)]
        extra = [f"{t[s:e]!r}({ty})" for s, e, ty in sorted(pred - gold)]
        print(f"- {t[:110]!r}")
        if missed:
            print(f"    missed/wrong boundary: {', '.join(missed)}")
        if extra:
            print(f"    predicted:             {', '.join(extra)}")
        shown += 1
        if shown >= n:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, nargs="+", help="one model, or several to combine (union)")
    ap.add_argument("--rules", action="store_true", help="add the honorific safety-net rules")
    ap.add_argument("--data", required=True)
    ap.add_argument("--baselines", nargs="*", default=[])
    ap.add_argument("--errors", type=int, default=15, help="how many mistakes to print")
    ap.add_argument("--threshold", type=float, default=None, help="entity threshold (recall knob); default: model's own")
    ap.add_argument("--sweep", action="store_true", help="try several thresholds (use on the DEV set only)")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    rows = load(a.data)
    gold = [r["spans"] for r in rows]

    from model import load_detector

    det = load_detector(a.model, device=a.device)
    if a.rules:
        import rules

        base_detect = det.detect
        det.detect = lambda text, *args, **kw: rules.apply(text, base_detect(text, *args, **kw))
    det.detect("warm up")
    if a.sweep:
        print(f"threshold sweep: {'+'.join(m.rstrip('/').split('/')[-1] for m in a.model)}{' +rules' if a.rules else ''} on {a.data} (overlap; DEV data only)")
        print(f"{'threshold':>9} {'precision':>10} {'recall':>8} {'F1':>6}   {'PERSON R':>9} {'ADDRESS R':>10}")
        for th in (0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05):
            res = score(gold, [det.detect(r["text"], entity_threshold=th) for r in rows])["overlap"]
            p, r, f = res["ALL"]
            print(f"{th:9.2f} {p:10.3f} {r:8.3f} {f:6.3f}   {res['PERSON'][1]:9.3f} {res['ADDRESS'][1]:10.3f}")
        return
    t0 = time.perf_counter()
    preds = [det.detect(r["text"], entity_threshold=a.threshold) for r in rows]
    ms = (time.perf_counter() - t0) * 1000 / max(1, len(rows))
    name = "+".join(m.rstrip("/").split("/")[-1] for m in a.model) + (" +rules" if a.rules else "")
    print(format_scores(score(gold, preds), f"{name} on {a.data} ({len(rows)} examples, {ms:.1f} ms/example on {det.device})"))
    for b in a.baselines:
        try:
            run = {"spacy": spacy_baseline, "presidio": presidio_baseline}[b]()
        except Exception as e:
            print(f"\n{b}: not available ({e})")
            continue
        bp = [run(r["text"]) for r in rows]
        print()
        print(format_scores(score(gold, bp), f"baseline: {b}"))
    if a.errors:
        print(f"\nfirst {a.errors} examples with mistakes:")
        show_errors(rows, preds, a.errors)


if __name__ == "__main__":
    main()
