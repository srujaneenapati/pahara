"""Real, human-labelled public data for testing (and training) the name detector.

  fewnerd     Few-NERD supervised test (DFKI, CC-BY-SA-4.0): Wikipedia English,
              entities labelled by hand. Only PERSON is used.
  naamapadam  Naamapadam (AI4Bharat, CC0): 11 Indian languages in their own
              scripts. Test sets labelled by hand; the ~5M-sentence train sets
              were labelled automatically (projected from English).

Neither set marks postal addresses (their LOC is cities/countries, which our
ADDRESS type does not cover), so everything here measures PERSON only, and
ADDRESS predictions are ignored.

    python realdata.py convert fewnerd  PARQUET  out.jsonl [--limit 5000]
    python realdata.py convert naamapadam hi_test.json out.jsonl [--limit N]
    python realdata.py eval --model models/x [models/y] --data out.jsonl
    python realdata.py fetch [--out data/real]   # download + build every test/train file used in the README
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time

FEWNERD_PERSON = 7          # coarse tag ids
FEWNERD_PLACE = {2, 4}      # building, location
NAAMAPADAM = {"B-PER": ("B", "PERSON"), "I-PER": ("I", "PERSON"), 1: ("B", "PERSON"), 2: ("I", "PERSON")}
NAAMAPADAM_PLACE = {"B-LOC": ("B", "IGNORE"), "I-LOC": ("I", "IGNORE"), 5: ("B", "IGNORE"), 6: ("I", "IGNORE")}
# IGNORE: these datasets label places (Gujarat, Mumbai) but not postal addresses.
# Marking them "not an entity" taught the model to skip place names and cost
# address recall (v4: 97.8% -> 91.3% on the dev set), so for training they are
# excluded from the loss instead (spans.bio_labels gives them -100).


def to_row(tokens, tags):
    """Join tokens with spaces; tags[i] is None or (bio, label) -> char spans."""
    text, spans, pos, cur = "", [], 0, None
    for tok, tag in zip(tokens, tags):
        if text:
            text += " "
            pos += 1
        start, end = pos, pos + len(tok)
        text += tok
        pos = end
        bio, lab = tag if tag else (None, None)
        if bio == "B" or (bio == "I" and (cur is None or cur[2] != lab)):
            if cur:
                spans.append(cur)
            cur = [start, end, lab]
        elif bio == "I":
            cur[1] = end
        else:
            if cur:
                spans.append(cur)
            cur = None
    if cur:
        spans.append(cur)
    return {"text": text, "spans": spans}


def convert_fewnerd(path, limit, seed, ignore_places=False):
    import pandas as pd
    d = pd.read_parquet(path)
    rows = []
    for toks, tags in zip(d.tokens, d.ner_tags):
        # Few-NERD has no B/I: consecutive tokens of one type form one entity
        bio, prev = [], None
        for t in tags:
            t = int(t)
            lab = "PERSON" if t == FEWNERD_PERSON else ("IGNORE" if ignore_places and t in FEWNERD_PLACE else None)
            bio.append(((("I" if prev == lab else "B"), lab)) if lab else None)
            prev = lab
        rows.append(to_row(list(toks), bio))
    return sample(rows, limit, seed)


def convert_naamapadam(path, limit, seed, ignore_places=False):
    tagmap = {**NAAMAPADAM, **(NAAMAPADAM_PLACE if ignore_places else {})}
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows.append(to_row(r["words"], [tagmap.get(t) for t in r["ner"]]))
    return sample(rows, limit, seed)


def has_name(r):
    return any(sp[2] == "PERSON" for sp in r["spans"])


def sample(rows, limit, seed):
    if limit and len(rows) > limit:
        rows = random.Random(seed).sample(rows, limit)
    return rows


def person_counts(gold, pred, mode):
    used, tp, fp = set(), 0, 0
    for ps, pe in pred:
        hit = None
        for i, (gs, ge) in enumerate(gold):
            if i in used:
                continue
            if (mode == "strict" and (gs, ge) == (ps, pe)) or (mode == "overlap" and ps < ge and gs < pe):
                hit = i
                break
        if hit is None:
            fp += 1
        else:
            used.add(hit)
            tp += 1
    return tp, fp, len(gold) - len(used)


def prf(c):
    tp, fp, fn = c
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def bootstrap(per_row, n=1000, seed=0):
    """95% interval for P, R, F1 by resampling sentences."""
    rng = random.Random(seed)
    k = len(per_row)
    stats = []
    for _ in range(n):
        c = [0, 0, 0]
        for _ in range(k):
            r = per_row[rng.randrange(k)]
            c[0] += r[0]; c[1] += r[1]; c[2] += r[2]
        stats.append(prf(c))
    out = []
    for j in range(3):
        v = sorted(s[j] for s in stats)
        out.append((v[int(0.025 * n)], v[int(0.975 * n) - 1]))
    return out


def evaluate(a):
    from model import load_detector
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    det = load_detector(a.model, device=a.device)
    det.detect("warm up")
    t0 = time.perf_counter()
    preds = []
    for r in rows:
        ents = det.detect(r["text"], entity_threshold=a.threshold)
        preds.append([(e[0], e[1]) for e in ents if e[2] == "PERSON"])
    ms = (time.perf_counter() - t0) * 1000 / max(1, len(rows))
    name = "+".join(m.rstrip("/").split("/")[-1] for m in a.model)
    n_ent = sum(sp[2] == "PERSON" for r in rows for sp in r["spans"])
    print(f"{name} on {a.data}: {len(rows)} sentences, {n_ent} person names, {ms:.1f} ms/sentence")
    for mode in ("overlap", "strict"):
        per_row = [person_counts([(s, e) for s, e, t in r["spans"] if t == "PERSON"], p, mode) for r, p in zip(rows, preds)]
        tot = [sum(x[i] for x in per_row) for i in range(3)]
        p, rc, f = prf(tot)
        ci = bootstrap(per_row, n=a.bootstrap)
        print(f"  PERSON {mode:7s}  P {100*p:5.1f} [{100*ci[0][0]:.1f}-{100*ci[0][1]:.1f}]  "
              f"R {100*rc:5.1f} [{100*ci[1][0]:.1f}-{100*ci[1][1]:.1f}]  "
              f"F1 {100*f:5.1f} [{100*ci[2][0]:.1f}-{100*ci[2][1]:.1f}]")
    if a.errors:
        print(f"\nsome misses and false alarms (overlap):")
        shown = 0
        for r, p in zip(rows, preds):
            gold = [(s, e) for s, e, t in r["spans"] if t == "PERSON"]
            miss = [r["text"][s:e] for s, e in gold if not any(ps < e and s < pe for ps, pe in p)]
            fa = [r["text"][s:e] for s, e in p if not any(s < ge and gs < e for gs, ge in gold)]
            if miss or fa:
                print(f"  missed {miss} | false alarm {fa} | {r['text'][:110]}")
                shown += 1
                if shown >= a.errors:
                    break


LANGS = ["hi", "bn", "mr", "ta", "te"]


def write(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n = sum(sp[2] == "PERSON" for r in rows for sp in r["spans"])
    print(f"  {path}: {len(rows)} sentences, {n} names", file=sys.stderr)


def mix(rows, limit, name_frac, seed):
    k = int(limit * name_frac)
    out = sample([r for r in rows if has_name(r)], k, seed) + sample([r for r in rows if not has_name(r)], limit - k, seed)
    random.Random(seed).shuffle(out)
    return out


def fetch(out, src, ignore_places=False):
    """Download the public datasets and build exactly the files used for the README numbers."""
    import os
    import zipfile
    from huggingface_hub import hf_hub_download
    os.makedirs(out, exist_ok=True)
    get = lambda repo, f: hf_hub_download(repo, f, repo_type="dataset", local_dir=os.path.join(src, repo.split("/")[1]))
    print("Few-NERD (CC-BY-SA-4.0)", file=sys.stderr)
    write(convert_fewnerd(get("DFKI-SLT/few-nerd", "supervised/test-00000-of-00001.parquet"), 5000, 0),
          f"{out}/fewnerd_test.jsonl")
    sfx = "_ignplaces" if ignore_places else ""
    write(mix(convert_fewnerd(get("DFKI-SLT/few-nerd", "supervised/train-00000-of-00001.parquet"), 0, 0, ignore_places),
              15000, 0.7, 1), f"{out}/train_fewnerd{sfx}.jsonl")
    train = []
    for lang in LANGS:
        print(f"Naamapadam {lang} (CC0)", file=sys.stderr)
        z = get("ai4bharat/naamapadam", f"data/{lang}_IndicNER_v1.0.zip")
        d = os.path.join(src, "naamapadam", "data", lang)
        zipfile.ZipFile(z).extractall(d)
        write(convert_naamapadam(os.path.join(d, f"{lang}_test.json"), 0, 0), f"{out}/naamapadam_{lang}_test.jsonl")
        rows = mix(convert_naamapadam(os.path.join(d, f"{lang}_train.json"), 0, 0, ignore_places), 4000, 0.7, 1)
        write(rows, f"{out}/train_np_{lang}{sfx}.jsonl")
        train += rows
    write(train, f"{out}/train_naamapadam5{sfx}.jsonl")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("kind", choices=["fewnerd", "naamapadam"])
    c.add_argument("src")
    c.add_argument("out")
    c.add_argument("--limit", type=int, default=0)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--only-with-names", action="store_true", help="keep only sentences that contain a person (training)")
    c.add_argument("--name-frac", type=float, default=None,
                   help="training mix: this share of --limit has names, the rest has none (teaches what is NOT a name)")
    fe = sub.add_parser("fetch")
    fe.add_argument("--out", default="data/real")
    fe.add_argument("--src", default="data/real_src", help="where the raw downloads go")
    fe.add_argument("--ignore-places", action="store_true", help="training files mark places IGNORE (suffix _ignplaces)")
    e = sub.add_parser("eval")
    e.add_argument("--model", nargs="+", required=True)
    e.add_argument("--data", required=True)
    e.add_argument("--threshold", type=float, default=None)
    e.add_argument("--device", default="auto")
    e.add_argument("--bootstrap", type=int, default=1000)
    e.add_argument("--errors", type=int, default=10)
    a = ap.parse_args()
    if a.cmd == "fetch":
        return fetch(a.out, a.src, a.ignore_places)
    if a.cmd == "convert":
        rows = (convert_fewnerd if a.kind == "fewnerd" else convert_naamapadam)(a.src, 0, a.seed)
        if a.only_with_names:
            rows = [r for r in rows if has_name(r)]
        if a.name_frac is not None and a.limit:
            k = int(a.limit * a.name_frac)
            rows = sample([r for r in rows if has_name(r)], k, a.seed) + \
                sample([r for r in rows if not has_name(r)], a.limit - k, a.seed)
            random.Random(a.seed).shuffle(rows)
        else:
            rows = sample(rows, a.limit, a.seed)
        with open(a.out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n = sum(len(r["spans"]) for r in rows)
        print(f"wrote {len(rows)} sentences with {n} person names to {a.out}", file=sys.stderr)
    else:
        evaluate(a)


if __name__ == "__main__":
    main()
