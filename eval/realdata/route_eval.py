"""Does Pahara's router send the right prompts to the strong model?

Data: routellm/gpt4_dataset (Apache-2.0), validation split: 10,000 real user
prompts (LMSYS-Chat, ShareGPT, Anthropic-HH, FLAN ...), each with a cheap
model's answer (Mixtral-8x7B) scored 1-5 by GPT-4 as judge.

"Cheap is good enough" = Mixtral score >= GOOD (default 4). A prompt routed
to the strong model is counted as answered well (an optimistic assumption
for the strong model, the same one RouteLLM makes).

For each threshold we report the share sent to the strong model and the
share of prompts answered well, against RANDOM routing with the same strong
share. A router is only worth having if it beats random.

    go build -o /tmp/routescore ./eval/realdata/routescore
    /tmp/routescore < valid.jsonl > scores.txt
    python eval/realdata/route_eval.py valid.jsonl scores.txt
"""
from __future__ import annotations

import argparse
import json


def auc(pos: list[float], neg: list[float]) -> float:
    """P(score of a 'needs strong' prompt > score of a 'cheap is fine' prompt)."""
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        avg = (i + j + 1) / 2
        rank_sum += avg * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    n1, n0 = len(pos), len(neg)
    return (rank_sum - n1 * (n1 + 1) / 2) / (n1 * n0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("scores")
    ap.add_argument("--good", type=int, default=4)
    ap.add_argument("--cheap-price", type=float, default=0.6, help="relative cost per request")
    ap.add_argument("--strong-price", type=float, default=10.0)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.data)]
    scores = [float(x) for x in open(a.scores)]
    assert len(rows) == len(scores)
    cheap_ok = [int(r["mixtral_score"]) >= a.good for r in rows]
    n = len(rows)
    base_ok = sum(cheap_ok) / n
    print(f"{n} real prompts; cheap model good enough (score >= {a.good}) on {100*base_ok:.1f}%\n")
    a_ = auc([s for s, ok in zip(scores, cheap_ok) if not ok], [s for s, ok in zip(scores, cheap_ok) if ok])
    print(f"AUC of the router score for 'cheap model will fail': {a_:.3f}  (0.5 = no better than chance)\n")
    print("threshold  to strong  answered well  random@same share  gain over random  cost vs all-strong")
    for t in [0.05, 0.1, 0.2, 0.25, 0.35, 0.45, 0.6]:
        strong = [s >= t for s in scores]
        share = sum(strong) / n
        well = sum(1 for st, ok in zip(strong, cheap_ok) if st or ok) / n
        rand = base_ok + share * (1 - base_ok)  # random routing: the strong share fixes failures proportionally
        cost = (share * a.strong_price + (1 - share) * a.cheap_price) / a.strong_price
        print(f"  {t:5.2f}     {100*share:5.1f}%     {100*well:6.1f}%        {100*rand:6.1f}%          "
              f"{100*(well-rand):+5.2f} pts        {100*cost:5.1f}%")
    by_src: dict[str, list] = {}
    for r, s, ok in zip(rows, scores, cheap_ok):
        by_src.setdefault(str(r["source"]), []).append((s, ok))
    print("\nper source (threshold 0.35): share to strong / cheap-fail rate / fails caught")
    for src, xs in sorted(by_src.items(), key=lambda kv: -len(kv[1]))[:6]:
        fails = [s for s, ok in xs if not ok]
        caught = sum(s >= 0.35 for s in fails)
        print(f"  {src:28s} n={len(xs):5d}  {100*sum(s >= 0.35 for s, _ in xs)/len(xs):5.1f}%  "
              f"{100*len(fails)/len(xs):5.1f}%  {caught}/{len(fails)}")


if __name__ == "__main__":
    main()
