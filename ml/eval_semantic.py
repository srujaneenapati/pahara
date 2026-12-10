"""Pick the semantic-cache threshold from data.

Two kinds of question pairs (as the gateway sees them: already redacted):
  same  - paraphrases that may share one answer
  diff  - near-misses that must NOT share an answer (open vs close, credit vs
          debit, increase vs decrease ...). Pairs that differ only in a number
          or placeholder are marked; the gateway's exact guard blocks those
          regardless of similarity, so they are reported separately.

A false hit gives a customer someone else's answer, a miss only costs money.
So the threshold is the lowest value with ZERO false hits on the near-misses
the guard does not catch, plus a safety margin.

    python eval_semantic.py                       # default model
    python eval_semantic.py --model intfloat/multilingual-e5-small
"""
from __future__ import annotations

import argparse
import re
import sys

from embed import DEFAULT_MODEL, Embedder, cosine

SAME = [
    ("How do I reset my net banking password?", "I forgot my internet banking password, what should I do?"),
    ("How do I reset my net banking password?", "net banking ka password kaise reset karein?"),
    ("What documents are needed to open a savings account?", "Which documents do I need for a new savings account?"),
    ("How can I update my mobile number in the bank records?", "I want to change the phone number linked to my account."),
    ("What are your branch timings on Saturday?", "Is the branch open on Saturdays, and till what time?"),
    ("How do I block my debit card?", "My debit card is lost, how can I block it?"),
    ("How long does a NEFT transfer take?", "How much time does NEFT take to reach the other account?"),
    ("Can I close my fixed deposit before maturity?", "Is premature withdrawal of an FD allowed?"),
    ("How do I download my account statement?", "Where can I get my bank statement as a PDF?"),
    ("Is [[PAN_1]] linked to my account?", "Can you check if [[PAN_1]] is linked with my account?"),
    ("What is the status of my refund for [[ORDER_1]]?", "Any update on the refund for [[ORDER_1]]?"),
    ("How do I add a nominee to my account?", "What is the process to register a nominee?"),
    ("What is the minimum balance for a savings account?", "How much balance must I keep in my savings account?"),
    ("How can I generate my debit card PIN?", "How do I set a new ATM PIN for my card?"),
    ("Does the policy cover pre-existing diseases?", "Are pre-existing illnesses covered under this policy?"),
    ("How do I file a claim for hospitalisation?", "What is the procedure to claim for a hospital stay?"),
    ("When will my order be delivered?", "What is the expected delivery date of my order?"),
    ("How do I cancel my order?", "I want to cancel the order I placed."),
    ("How do I return a damaged product?", "The item arrived damaged, how can I return it?"),
    ("What is the late payment fee on my credit card?", "How much is charged if I pay my credit card bill late?"),
    ("How do I link Aadhaar with my bank account?", "aadhaar ko bank account se kaise link karein?"),
    ("Can I change my delivery address after ordering?", "Is it possible to update the shipping address for an order already placed?"),
    ("How do I activate UPI on my account?", "How can I start using UPI with this bank account?"),
    ("What is the interest rate on a home loan?", "What home loan interest rate do you offer?"),
    ("How do I get a duplicate passbook?", "I lost my passbook, how do I get a new one?"),
]

DIFF = [
    ("How do I open a savings account?", "How do I close my savings account?"),
    ("How do I block my credit card?", "How do I block my debit card?"),
    ("How do I increase my credit card limit?", "How do I decrease my credit card limit?"),
    ("How do I activate international usage on my card?", "How do I deactivate international usage on my card?"),
    ("How do I add a nominee?", "How do I remove a nominee?"),
    ("What is the interest rate on a home loan?", "What is the interest rate on a car loan?"),
    ("What is the interest rate on a fixed deposit?", "What is the interest rate on a recurring deposit?"),
    ("How do I cancel my order?", "How do I cancel my return request?"),
    ("Does the policy cover dental treatment?", "Does the policy cover maternity expenses?"),
    ("How long does NEFT take?", "How long does RTGS take?"),
    ("What is the late fee on my credit card?", "What is the annual fee on my credit card?"),
    ("Can I withdraw my FD before maturity?", "Can I renew my FD after maturity?"),
    ("How do I link Aadhaar with my account?", "How do I link PAN with my account?"),
    ("How do I update my email address?", "How do I update my postal address?"),
    ("How do I start a SIP?", "How do I stop a SIP?"),
    ("Is the branch open on Saturday?", "Is the branch open on Sunday?"),
    ("What documents are needed for a personal loan?", "What documents are needed for a gold loan?"),
    ("How do I return a damaged product?", "How do I exchange a product for a different size?"),
    ("Can I pay my bill with UPI?", "Can I pay my bill with a credit card?"),
    ("How do I reset my net banking password?", "How do I reset my mobile banking MPIN?"),
    ("Is my claim approved?", "Why was my claim rejected?"),
    ("How do I get a home loan?", "How do I prepay my home loan?"),
    ("My account was debited twice, please refund.", "My account was not debited, is the payment done?"),
    # differ only in a number or placeholder: the gateway's guard blocks these
    ("What is the refund status for order 4471?", "What is the refund status for order 4472?"),
    ("Is [[PAN_1]] linked to my account?", "Are [[PAN_1]] and [[PAN_2]] linked to my account?"),
    ("Transfer 5000 to my savings account.", "Transfer 50000 to my savings account."),
]

NUM = re.compile(r"\d+(?:[.,]\d+)*")
HOLD = re.compile(r"\[\[[A-Z_]+_\d+\]\]")


# Mutually exclusive terms: two questions may share an answer only if, for
# every group, they mention the same members. Mirrors internal/cache/keywords.go.
GROUPS = [
    "monday tuesday wednesday thursday friday saturday sunday weekday weekend holiday",
    "january february march april may june july august september october november december",
    "open close", "activate deactivate enable disable", "increase decrease raise reduce lower",
    "add remove delete", "start stop pause resume cancel", "block unblock", "link unlink delink",
    "before after", "approved rejected declined pending", "credit debit prepaid forex",
    "neft rtgs imps upi cheque swift", "home car personal gold education business vehicle two-wheeler",
    "fixed recurring fd rd savings current salary", "aadhaar pan passport voter",
    "email postal address phone mobile", "late annual joining renewal foreclosure processing",
    "password pin mpin otp", "refund replacement exchange return", "domestic international",
    "net mobile", "renew withdraw prepay",
]
GROUP_OF = {w: i for i, g in enumerate(GROUPS) for w in g.split()}
WORD = re.compile(r"[a-z][a-z-]*")


def keywords(q: str) -> str:
    found = {}
    for w in WORD.findall(q.lower()):
        if w in GROUP_OF:
            found.setdefault(GROUP_OF[w], set()).add(w)
    return ";".join(f"{g}:{','.join(sorted(ws))}" for g, ws in sorted(found.items()))


def guard(q: str, use_keywords: bool = True) -> str:
    holders = HOLD.findall(q)
    plain = HOLD.sub(" ", q)
    g = "|".join([n.replace(",", "").replace(".", "") for n in NUM.findall(plain)] + holders)
    return g + ("#" + keywords(q) if use_keywords else "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--floor", type=float, default=0.90,
                    help="never recommend below this: the keyword list cannot know every contrast in real traffic")
    a = ap.parse_args()
    emb = Embedder(a.model)
    texts = sorted({t for pair in SAME + DIFF for t in pair})
    vec = dict(zip(texts, emb.embed(texts)))
    sim = lambda p: cosine(vec[p[0]], vec[p[1]])
    same = [(sim(p), p) for p in SAME]
    n_only = sum(guard(x, False) != guard(y, False) for x, y in DIFF)
    diff_open = [(sim(p), p) for p in DIFF if guard(p[0]) == guard(p[1])]
    diff_guarded = [(sim(p), p) for p in DIFF if guard(p[0]) != guard(p[1])]
    same_blocked = [p for p in SAME if guard(p[0]) != guard(p[1])]
    same = [(s, p) for s, p in same if guard(p[0]) == guard(p[1])]
    print(f"guards: numbers/placeholders block {n_only} near-misses; with keyword groups {len(diff_guarded)}/{len(DIFF)}"
          f" are blocked before similarity is even looked at")
    print(f"guards also wrongly block {len(same_blocked)}/{len(SAME)} paraphrases (they just go to the model):")
    for x, y in same_blocked:
        print(f"    {x!r} / {y!r}")
    if not diff_open:
        print("every near-miss is caught by the guards")
        diff_open = [(0.0, ("", ""))]

    worst_diff = max(s for s, _ in diff_open)
    threshold = round(min(0.99, max(a.floor, worst_diff + a.margin)), 3)
    print(f"model: {a.model}\n")
    print("Hardest near-misses (must stay below the threshold):")
    for s, (x, y) in sorted(diff_open, reverse=True)[:6]:
        print(f"  {s:.3f}  {x!r} / {y!r}")
    print("\nThreshold sweep:")
    print("  thr    paraphrases hit   near-miss false hits")
    for t in [0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.95, threshold]:
        hit = sum(s >= t for s, _ in same)
        fh = sum(s >= t for s, _ in diff_open)
        print(f"  {t:.3f}  {hit:3d}/{len(SAME)} ({100*hit/len(SAME):5.1f}%)   {fh}/{len(DIFF)}")
    hit = sum(s >= threshold for s, _ in same)
    print(f"\nRecommended threshold: {threshold}  (max of floor {a.floor} and hardest near-miss {worst_diff:.3f} + {a.margin})")
    print(f"At that threshold {hit}/{len(SAME)} paraphrases share an answer; the rest just go to the model.")
    print("Note: these pairs are a small hand-written dev set. Re-check on your own traffic before relying on it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
