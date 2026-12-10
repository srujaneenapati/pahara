"""How well does each model work behind Pahara?

For a set of realistic business tasks containing Indian personal data, send
each through the gateway and measure, per model:
  refusal rate   the model refused (often triggered by how placeholders are explained)
  fidelity       every original value that the task needs appears in the final reply,
                 i.e. the model copied the placeholders exactly and Pahara restored them
  invented       the reply contains a bracket token the model made up, e.g. [[REFUND_DATE]]

Each task runs --repeats times at --temperature, because refusals are random:
one run proves nothing.

    pip install openai
    python eval/placeholder_eval.py --models llama-local --keys pk-token pk-synthetic --direct http://localhost:11434/v1
"""
import argparse
import re

from openai import OpenAI

TASKS = [
    ("Write a 2-line refund confirmation for PAN ABCPE1234F, refund to UPI asha@okicici.", ["ABCPE1234F", "asha@okicici"]),
    ("Draft an SMS to the customer saying their loan is approved. Start with 'To: 9876543210'.", ["9876543210"]),
    ("Write an email to priya.sharma@example.in confirming her KYC with PAN BNZPM2501F is complete.", ["priya.sharma@example.in", "BNZPM2501F"]),
    ("Create a JSON object with fields pan and phone for PAN AAACR5055K and phone +91 91234 56789.", ["AAACR5055K", "91234 56789"]),
    ("Summarise in one line, keeping the UPI ID: customer (UPI rahul.k@ybl, phone 9988776655) reports a failed payment of Rs 2,400.", ["rahul.k@ybl"]),
    ("Reply to the vendor with GSTIN 29ABCPE1234F1Z7 saying their invoice is approved.", ["29ABCPE1234F1Z7"]),
    ("Write one line asking the customer at 8765432109 to confirm their IFSC HDFC0001234.", ["HDFC0001234"]),
    ("Translate to Hindi: 'Your refund to UPI meena@oksbi has been processed.'", ["meena@oksbi"]),
]
TOKEN = re.compile(r"\[\[[A-Za-z0-9_]+\]\]")
REFUSAL = re.compile(r"(?i)\b(i can(no|')t|i am unable|i'm unable|i won't|cannot (help|provide|assist)|not able to (help|provide))")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway", default="http://localhost:8080/v1")
    ap.add_argument("--keys", nargs="+", default=["pk-dev-risk"],
                    help="one API key per policy variant to compare (see eval/eval.yaml)")
    ap.add_argument("--models", nargs="+", default=["llama-local"])
    ap.add_argument("--direct", default="", help="baseline without the gateway, e.g. http://localhost:11434/v1 (Ollama)")
    ap.add_argument("--direct-model", default="llama3.2")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--show", action="store_true", help="print every reply")
    a = ap.parse_args()
    n = len(TASKS) * a.repeats
    print(f"{'model / key':<30} {'refused':>8} {'fidelity':>9} {'invented':>9}  (n={n}: {len(TASKS)} tasks x {a.repeats})")
    runs = [(m, k, a.gateway) for m in a.models for k in a.keys]
    if a.direct:  # control group: raw prompts straight to the model, no Pahara
        runs.insert(0, (a.direct_model, "DIRECT (no gateway)", a.direct))
    for model, key, url in runs:
        client = OpenAI(base_url=url, api_key=key if url == a.gateway else "unused")
        refused = faithful = invented = 0
        for prompt, needed in TASKS:
            for _ in range(a.repeats):
                r = client.chat.completions.create(model=model, temperature=a.temperature, max_tokens=200,
                                                   messages=[{"role": "user", "content": prompt}])
                text = r.choices[0].message.content or ""
                ref = bool(REFUSAL.search(text))
                ok = all(v in text for v in needed)
                inv = bool(TOKEN.search(text))
                refused += ref
                faithful += ok
                invented += inv
                if a.show or ref or not ok or inv:
                    tag = "REFUSED" if ref else ("MISSING VALUE" if not ok else ("INVENTED TOKEN" if inv else "ok"))
                    print(f"  [{model} {key}] {tag}: {prompt[:50]}...\n      -> {text[:150]!r}")
        print(f"{model + ' / ' + key:<30} {refused / n:>8.0%} {faithful / n:>9.0%} {invented / n:>9.0%}")


if __name__ == "__main__":
    main()
