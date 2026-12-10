"""Train a learned router: predict whether a cheap model's answer will be good
enough, from the prompt alone.

Data: routellm/gpt4_dataset (Apache-2.0). Train split (109k real prompts) for
fitting and model selection; the 10k validation split is touched once, at
the end, for the reported numbers. Label: "cheap fails" = Mixtral score < 4.

Two feature sets:
  tfidf  word + character n-grams, logistic regression (fast, tiny)
  embed  multilingual MiniLM sentence embeddings (the semantic cache's model)
         + logistic regression; the sidecar serves this one on /route

    python train_router.py --data DIR --features embed --out models/router
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.sparse import hstack


def load(path, limit=None):
    xs, ys = [], []
    for i, line in enumerate(open(path)):
        if limit and i >= limit:
            break
        r = json.loads(line)
        xs.append(r["prompt"])
        ys.append(int(int(r["mixtral_score"]) < 4))
    return xs, np.array(ys)


def route_table(p, y, base_ok):
    """Answered-well share vs random routing at the same strong share."""
    out = []
    for share in [0.1, 0.2, 0.3, 0.5]:
        t = np.quantile(p, 1 - share)
        strong = p >= t
        well = np.mean(strong | (y == 0))
        rand = base_ok + strong.mean() * (1 - base_ok)
        caught = (strong & (y == 1)).sum() / max(1, y.sum())
        out.append((strong.mean(), well, rand, caught))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with train.jsonl and valid.jsonl")
    ap.add_argument("--features", choices=["tfidf", "embed"], default="tfidf")
    ap.add_argument("--train-limit", type=int, default=None)
    ap.add_argument("--max-chars", type=int, default=2000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    xtr, ytr = load(os.path.join(a.data, "train.jsonl"), a.train_limit)
    xva, yva = load(os.path.join(a.data, "valid.jsonl"))
    xtr = [x[:a.max_chars] for x in xtr]
    xva = [x[:a.max_chars] for x in xva]
    # model selection on a slice of TRAIN, never on valid
    cut = int(len(xtr) * 0.9)
    t0 = time.time()
    if a.features == "tfidf":
        wv = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True)
        cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=200_000, sublinear_tf=True)
        feat = lambda fit, xs: hstack([wv.fit_transform(xs), cv.fit_transform(xs)]).tocsr() if fit else \
            hstack([wv.transform(xs), cv.transform(xs)]).tocsr()
        Xfit = feat(True, xtr[:cut])
        Xsel = feat(False, xtr[cut:])
    else:
        from embed import Embedder
        emb = Embedder()
        cache = os.path.join(a.data, f"emb_cache_{len(xtr)}.npz")
        if os.path.exists(cache):
            z = np.load(cache)
            Etr, Eva = z["tr"], z["va"]
        else:
            Etr = np.array(emb.embed(xtr, batch_size=64), dtype=np.float32)
            Eva = np.array(emb.embed(xva, batch_size=64), dtype=np.float32)
            np.savez(cache, tr=Etr, va=Eva)
        # length features help: long prompts are harder
        lf = lambda xs: np.array([[np.log1p(len(x)), x.count("\n") / 10] for x in xs], dtype=np.float32)
        Xall = np.hstack([Etr, lf(xtr)])
        Xfit, Xsel = Xall[:cut], Xall[cut:]
    print(f"features ready in {time.time()-t0:.0f}s")
    best = None
    for C in [0.1, 0.3, 1, 3]:
        m = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(Xfit, ytr[:cut])
        auc = roc_auc_score(ytr[cut:], m.predict_proba(Xsel)[:, 1])
        print(f"  C={C}: selection AUC {auc:.3f}")
        if best is None or auc > best[0]:
            best = (auc, C)
    C = best[1]
    # refit on all of train with the chosen C, evaluate once on valid
    if a.features == "tfidf":
        Xtr = feat(True, xtr)
        Xva = feat(False, xva)
    else:
        Xtr = np.hstack([Etr, lf(xtr)])
        Xva = np.hstack([Eva, lf(xva)])
    m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xtr, ytr)
    p = m.predict_proba(Xva)[:, 1]
    base_ok = 1 - yva.mean()
    print(f"\n[{a.features}] held-out valid ({len(xva)} prompts): AUC {roc_auc_score(yva, p):.3f} (C={C})")
    print("  to strong  answered well  random@same  gain     cheap failures caught")
    for share, well, rand, caught in route_table(p, yva, base_ok):
        print(f"   {100*share:5.1f}%     {100*well:5.1f}%       {100*rand:5.1f}%    {100*(well-rand):+5.2f}    {100*caught:5.1f}%")
    if a.out and a.features == "tfidf":
        import joblib
        os.makedirs(a.out, exist_ok=True)
        joblib.dump({"word": wv, "char": cv, "model": m, "max_chars": a.max_chars}, os.path.join(a.out, "router.joblib"),
                    compress=3)
        json.dump({"kind": "tfidf", "max_chars": a.max_chars, "C": C,
                   "train": "routellm/gpt4_dataset train (Apache-2.0), label mixtral_score<4",
                   "valid_auc": float(roc_auc_score(yva, p)),
                   "share_thresholds": {str(s): float(np.quantile(p, 1 - s)) for s in [0.1, 0.2, 0.3, 0.5]}},
                  open(os.path.join(a.out, "router.json"), "w"), indent=1)
        print(f"saved {a.out}/router.joblib")
    if a.out and a.features == "embed":
        os.makedirs(a.out, exist_ok=True)
        json.dump({"embed_model": emb.name, "coef": m.coef_[0].tolist(), "intercept": float(m.intercept_[0]),
                   "features": "embedding+log1p(len)+newlines/10", "max_chars": a.max_chars,
                   "train": "routellm/gpt4_dataset train (Apache-2.0), label mixtral_score<4",
                   "valid_auc": float(roc_auc_score(yva, p)),
                   "share_thresholds": {str(s): float(np.quantile(p, 1 - s)) for s in [0.1, 0.2, 0.3, 0.5]}},
                  open(os.path.join(a.out, "router.json"), "w"))
        print(f"saved {a.out}/router.json")


if __name__ == "__main__":
    main()
