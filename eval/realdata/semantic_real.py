"""Semantic cache on real customer questions: how often would it reuse an
answer, and how often would that answer be WRONG?

Banking77 (PolyAI, CC-BY-4.0): real online-banking customer queries labelled
with 77 fine-grained intents (card_arrival, card_delivery_estimate,
lost_or_stolen_card, ...). Queries arrive one by one in random order; each
is answered from the cache if an earlier query passes the gateway's guards
and is similar enough. A reused answer counts as correct only if the earlier
query had the SAME intent. That is generous: two queries with the same
intent can still need different answers.

Bitext customer support (CDLA-Sharing-1.0): 27k queries with 27 intents and
template slots ({{Order Number}}), which we turn into Pahara placeholders.

The keyword groups were written before this data was looked at, so this is a
held-out test of the guards.

    python eval/realdata/semantic_real.py --data /path/to/realdata
"""
from __future__ import annotations

import argparse
import os
import random
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "ml"))
from embed import Embedder  # noqa: E402
from eval_semantic import guard  # noqa: E402  (mirrors internal/cache Guard + Keywords)


def simulate(texts, intents, vecs, guards, thresholds, seed=0):
    """Stream the queries; for each threshold return (hit rate, wrong-answer rate among hits)."""
    order = list(range(len(texts)))
    random.Random(seed).shuffle(order)
    res = {t: [0, 0] for t in thresholds}  # hits, wrong
    seen: dict[str, list[int]] = {}
    for i in order:
        cands = seen.get(guards[i], [])
        if cands:
            sims = vecs[cands] @ vecs[i]
            j = int(np.argmax(sims))
            best, who = float(sims[j]), cands[j]
            for t in thresholds:
                if best >= t:
                    res[t][0] += 1
                    res[t][1] += intents[who] != intents[i]
        seen.setdefault(guards[i], []).append(i)
    n = len(texts)
    return {t: (h / n, (w / h if h else 0.0)) for t, (h, w) in res.items()}


def report(name, texts, intents, vecs, thresholds):
    exact = len(texts) - len(set(texts))
    print(f"\n== {name}: {len(texts)} queries, {len(set(intents))} intents; exact repeats {exact} ({100*exact/len(texts):.1f}%)")
    with_kw = [guard(t) for t in texts]
    without_kw = [guard(t, use_keywords=False) for t in texts]
    a = simulate(texts, intents, vecs, without_kw, thresholds)
    b = simulate(texts, intents, vecs, with_kw, thresholds)
    print("  threshold | numbers guard only: reuse  wrong | + keyword guard: reuse  wrong")
    for t in thresholds:
        print(f"    {t:.2f}    |              {100*a[t][0]:5.1f}%  {100*a[t][1]:5.1f}% |"
              f"           {100*b[t][0]:5.1f}%  {100*b[t][1]:5.1f}%")
    return a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--bitext-sample", type=int, default=8000)
    a = ap.parse_args()
    thresholds = [0.80, 0.85, 0.90, 0.93, 0.95, 0.97]
    emb = Embedder()

    b = pd.read_parquet(os.path.join(a.data, "banking77/data/test-00000-of-00001.parquet"))
    texts, intents = b.text.tolist(), b.label.tolist()
    vecs = np.array(emb.embed(texts, batch_size=64), dtype=np.float32)
    report("Banking77 test (real customer queries)", texts, intents, vecs, thresholds)

    bt = pd.read_csv(os.path.join(a.data, "Bitext-customer-support-llm-chatbot-training-dataset",
                                  "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"))
    bt = bt.sample(n=min(a.bitext_sample, len(bt)), random_state=0)
    slot = re.compile(r"\{\{\s*([^}]+?)\s*\}\}")
    to_holder = lambda s: slot.sub(lambda m: "[[" + re.sub(r"\W+", "_", m.group(1).upper()) + "_1]]", s)
    texts = [to_holder(t) for t in bt.instruction.tolist()]
    intents = bt.intent.tolist()
    vecs = np.array(emb.embed(texts, batch_size=64), dtype=np.float32)
    report(f"Bitext customer support ({len(texts)} sampled)", texts, intents, vecs, thresholds)
    print("\nwrong = the reused answer came from a query with a DIFFERENT intent")


if __name__ == "__main__":
    main()
