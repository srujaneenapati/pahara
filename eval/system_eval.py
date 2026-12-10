"""Whole-system test: run hand-written messages through the real gateway
(rules + checksums + ML model, exactly as deployed) and score every type.

Two kinds of numbers:
  detection  per-type precision / recall / F1 (overlap and exact), 95% intervals
  leaks      the privacy number: how many marked values still appear verbatim
             in the text the model provider would receive, and in how many messages

    bin/pahara serve -config deploy/pahara-ml.yaml        # gateway with the ML detector on
    python ml/serve.py --mode balanced=... --mode high_recall=...
    python ml/testset/label.py export ml/testset/blind_system.md ml/testset/blind_system.jsonl
    python eval/system_eval.py ml/testset/blind_system.jsonl --key pk-dev-support
    python eval/system_eval.py ... --key pk-dev-risk          # the strict / high-recall policy

Blind set: leave --errors at 0, so you only ever see scores.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.request
from collections import defaultdict

# types the gateway does not detect yet (see ml/testset/label.py NOT_COVERED)
ORIGINAL = {"PERSON", "ADDRESS", "AADHAAR", "PAN", "GSTIN", "UPI_ID", "IFSC", "PHONE", "EMAIL", "CARD",
            "PASSPORT", "VOTER_ID", "BANK_ACCOUNT"}
# added after the first whole-system blind test
ADDED = {"AGE", "DATE_OF_BIRTH", "PATIENT_ID", "POLICY_NUMBER", "EMPLOYEE_ID", "CUSTOMER_ID", "DRIVING_LICENSE",
         "UAN", "VEHICLE_REGISTRATION", "DATE", "OTHER_ID"}
COVERED = ORIGINAL | ADDED


def scan(url, key, text):
    req = urllib.request.Request(url + "/v1/pahara/scan?spans=1", data=json.dumps({"text": text}).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def byte_to_char(text):
    """Map Go byte offsets to Python string offsets."""
    m, b = {}, 0
    for i, ch in enumerate(text):
        m[b] = i
        b += len(ch.encode("utf-8"))
    m[b] = len(text)
    return m


def match(gold, pred, mode):
    used, tp = set(), 0
    for ps, pe, pt in pred:
        for i, (gs, ge, gt) in enumerate(gold):
            if i in used or gt != pt:
                continue
            if (mode == "exact" and (gs, ge) == (ps, pe)) or (mode == "overlap" and ps < ge and gs < pe):
                used.add(i)
                tp += 1
                break
    return tp, len(pred) - tp, len(gold) - tp


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def boot(rows, n=1000):
    rng = random.Random(0)
    f1s, recs = [], []
    for _ in range(n):
        c = [0, 0, 0]
        for _ in rows:
            x = rows[rng.randrange(len(rows))]
            c = [c[i] + x[i] for i in range(3)]
        p, r, f = prf(*c)
        f1s.append(f)
        recs.append(r)
    f1s.sort()
    recs.sort()
    return (recs[int(.025 * n)], recs[int(.975 * n) - 1]), (f1s[int(.025 * n)], f1s[int(.975 * n) - 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--gateway", default="http://localhost:8080")
    ap.add_argument("--key", required=True)
    ap.add_argument("--errors", type=int, default=0, help="show mistakes (dev sets only, never the blind set)")
    ap.add_argument("--ml", default="http://127.0.0.1:8090", help="ML service to check first ('' to skip)")
    a = ap.parse_args()
    if a.ml:
        # the gateway fails open: with the ML service down, names pass through
        # silently, and the run would measure rules only
        try:
            with urllib.request.urlopen(a.ml + "/healthz", timeout=3) as h:
                print("ML service:", ", ".join(json.load(h).get("modes", {})) or "no modes")
        except Exception as e:
            sys.exit(f"The ML service at {a.ml} is not reachable ({e}).\n"
                     f"Start ml/serve.py first, or pass --ml '' to measure the rules alone.")
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    per_type = defaultdict(lambda: {"overlap": [0, 0, 0], "exact": [0, 0, 0]})
    all_rows = []
    leaked, leak_msgs, gold_total, mistakes = 0, 0, 0, []
    by_group = {"original 13 types": [0, 0], "types added after the blind test": [0, 0]}
    gap_total, gap_leaked = defaultdict(int), defaultdict(int)
    detector_down = 0
    for r in rows:
        out = scan(a.gateway, a.key, r["text"])
        if "blocked" in out:
            # the policy refused to send the message at all (e.g. a card number): nothing leaks
            red = ""
        else:
            red = out["redacted"]
        if any(e["type"] == "DETECTOR_UNAVAILABLE" for e in out.get("entities", [])):
            detector_down += 1
        b2c = byte_to_char(r["text"])
        pred = [(b2c.get(e["start"], 0), b2c.get(e["end"], 0), e["type"]) for e in out.get("entities", [])
                if e["type"] != "DETECTOR_UNAVAILABLE"]
        allgold = [tuple(s) for s in r["spans"]]
        gold = [g for g in allgold if g[2] in COVERED]
        for s_, e_, t_ in allgold:
            if t_ not in COVERED:
                gap_total[t_] += 1
                gap_leaked[t_] += r["text"][s_:e_] in red
        for t in {g[2] for g in gold} | {p[2] for p in pred}:
            for mode in ("overlap", "exact"):
                c = match([g for g in gold if g[2] == t], [p for p in pred if p[2] == t], mode)
                per_type[t][mode] = [per_type[t][mode][i] + c[i] for i in range(3)]
        all_rows.append(match(gold, pred, "overlap"))
        # leak check: the gold value itself appears in what the provider would receive
        msg_leak = [r["text"][s:e] for s, e, _ in gold if r["text"][s:e] in red]
        for s_, e_, t_ in gold:
            k = "original 13 types" if t_ in ORIGINAL else "types added after the blind test"
            by_group[k][0] += 1
            by_group[k][1] += r["text"][s_:e_] in red
        leaked += len(msg_leak)
        leak_msgs += bool(msg_leak)
        gold_total += len(gold)
        if a.errors and (msg_leak or match(gold, pred, "overlap")[1]):
            fa = [r["text"][s:e] + f" ({t})" for s, e, t in pred if not any(s < ge and gs < e and t == gt for gs, ge, gt in gold)]
            mistakes.append(f"  leaked {msg_leak} | false alarms {fa} | {r['text'][:100]!r}")

    with_pii = sum(1 for r in rows if any(sp[2] in COVERED for sp in r["spans"]))
    print(f"{a.data}: {len(rows)} messages ({with_pii} with personal data), {gold_total} marked values, key {a.key}")
    if detector_down:
        print(f"  WARNING: the ML detector was unavailable for {detector_down} messages; start ml/serve.py")
    print(f"\nLEAKS: {leaked} of {gold_total} values ({100 * leaked / max(1, gold_total):.1f}%) reached the provider "
          f"verbatim, in {leak_msgs} of {with_pii} messages ({100 * leak_msgs / max(1, with_pii):.1f}%)")
    for k, (n, l) in by_group.items():
        if n:
            print(f"  {k:34s} {l:3d} of {n:3d} leaked ({100 * l / n:.1f}%)")
    print("\n  type                  n   overlap P    R     F1  |  exact F1")
    for t in sorted(per_type, key=lambda t: -sum(per_type[t]["overlap"][i] for i in (0, 2))):
        o, e = per_type[t]["overlap"], per_type[t]["exact"]
        p, rc, f = prf(*o)
        print(f"  {t:20s} {o[0] + o[2]:4d}   {100 * p:5.1f} {100 * rc:5.1f} {100 * f:5.1f}  |  {100 * prf(*e)[2]:5.1f}")
    tot = [sum(x[i] for x in all_rows) for i in range(3)]
    p, rc, f = prf(*tot)
    (rl, rh), (fl, fh) = boot(all_rows)
    print(f"  {'ALL':20s} {tot[0] + tot[2]:4d}   {100 * p:5.1f} {100 * rc:5.1f} {100 * f:5.1f}"
          f"   (recall 95% CI {100 * rl:.1f}-{100 * rh:.1f}, F1 {100 * fl:.1f}-{100 * fh:.1f})")
    if gap_total:
        print(f"\nNOT COVERED YET (Pahara has no detector for these): "
              f"{sum(gap_leaked.values())} of {sum(gap_total.values())} values reached the provider")
        for t in sorted(gap_total, key=lambda t: -gap_total[t]):
            print(f"  {t:22s} {gap_leaked[t]:3d} of {gap_total[t]:3d} leaked")
    if mistakes:
        print("\nmistakes:")
        print("\n".join(mistakes[: a.errors]))


if __name__ == "__main__":
    sys.exit(main())
