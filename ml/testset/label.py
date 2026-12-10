"""Convert inline-labelled examples ([text](LABEL)) to JSONL spans, and check them.

    python ml/testset/label.py check  ml/testset/my_testset.md
    python ml/testset/label.py export ml/testset/my_testset.md ml/testset/my_testset.jsonl
    python ml/testset/label.py export ml/testset/blind_testset.md ml/testset/blind_testset.jsonl --allow-warnings
        (--allow-warnings keeps intentional oddities such as OCR noise "5ANGEETHA";
         overlap with development sets is never allowed for a blind set)
"""
import json
import re
import sys
from collections import Counter

LABELS = {"PERSON", "ADDRESS"}
# the whole-system test set (blind_system.md) marks every kind of personal data
SYSTEM_LABELS = LABELS | {"AADHAAR", "PAN", "GSTIN", "UPI_ID", "IFSC", "PHONE", "EMAIL", "CARD", "PASSPORT",
                          "VOTER_ID", "BANK_ACCOUNT"}

# detectors added after the first whole-system blind test
SYSTEM_LABELS = SYSTEM_LABELS | {"AGE", "DATE_OF_BIRTH", "PATIENT_ID", "POLICY_NUMBER", "EMPLOYEE_ID",
                                 "CUSTOMER_ID", "DRIVING_LICENSE", "UAN", "VEHICLE_REGISTRATION", "DATE", "OTHER_ID"}
# Sensitive data Pahara does not detect yet: allowed in the system set and
# reported separately by eval/system_eval.py as a coverage gap.
NOT_COVERED = {"ABHA", "RATION_CARD"}
ALIASES = {"ACCOUNT": "BANK_ACCOUNT", "PHONE_NUMBER": "PHONE", "NAME": "PERSON", "UPI": "UPI_ID"}

_VD = [[0,1,2,3,4,5,6,7,8,9],[1,2,3,4,0,6,7,8,9,5],[2,3,4,0,1,7,8,9,5,6],[3,4,0,1,2,8,9,5,6,7],
       [4,0,1,2,3,9,5,6,7,8],[5,9,8,7,6,0,4,3,2,1],[6,5,9,8,7,1,0,4,3,2],[7,6,5,9,8,2,1,0,4,3],
       [8,7,6,5,9,3,2,1,0,4],[9,8,7,6,5,4,3,2,1,0]]
_VP = [[0,1,2,3,4,5,6,7,8,9],[1,5,7,6,2,8,3,0,9,4],[5,8,0,3,7,9,6,1,4,2],[8,9,1,6,0,4,3,5,2,7],
       [9,4,5,3,1,2,6,8,7,0],[4,2,8,6,5,7,3,9,0,1],[2,7,9,3,8,0,6,4,1,5],[7,0,4,6,9,1,3,2,5,8]]


def checksum_problem(lab, v):
    """Why a marked ID would (rightly) not be detected, or None."""
    d = re.sub(r"\D", "", v)
    if lab == "AADHAAR":
        c = 0
        for i, ch in enumerate(reversed(d)):
            c = _VD[c][_VP[i % 8][int(ch)]]
        if len(d) != 12 or c != 0 or d[0] < "2":
            return "is not a valid Aadhaar number (checksum)"
    if lab == "CARD":
        s = sum((int(x) * 2 - 9 if int(x) * 2 > 9 else int(x) * 2) if i % 2 else int(x)
                for i, x in enumerate(reversed(d)))
        if s % 10 or not 13 <= len(d) <= 19:
            return "is not a valid card number (Luhn)"
    if lab == "PAN" and not re.fullmatch(r"[A-Z]{3}[ABCFGHLJPT][A-Z][0-9]{4}[A-Z]", v.upper()):
        return "is not a valid PAN format"
    return None
MARK = re.compile(r"\[([^\[\]]+)\]\(([A-Z_]+)\)")


def parse(path):
    system = "system" in path
    allowed = (SYSTEM_LABELS | NOT_COVERED) if system else LABELS
    raw = open(path, encoding="utf-8").read()
    blocks = [b.strip() for b in re.split(r"\n\s*\n", raw)]
    rows, problems = [], []
    for n, b in enumerate(blocks, 1):
        lines = [l for l in b.splitlines() if not l.lstrip().startswith("#")]
        b = "\n".join(lines).strip()
        if not b:
            continue
        text, spans, pos = "", [], 0
        for m in MARK.finditer(b):
            text += b[pos:m.start()]
            val, lab = m.group(1), m.group(2)
            if system:
                lab = ALIASES.get(lab, lab)
            if lab not in allowed:
                problems.append(f"example {n}: unknown label {lab!r} (use {', '.join(sorted(allowed))})")
            start = len(text)
            text += val
            spans.append([start, len(text), lab])
            pos = m.end()
        text += b[pos:]
        if re.search(r"\]\([A-Za-z_]+\)|\[[^\]]*\]\(", text):
            problems.append(f"example {n}: looks like a broken label: {text[:60]!r}")
        for s, e, lab in spans:
            v = text[s:e]
            if v != v.strip():
                problems.append(f"example {n}: {lab} has leading/trailing spaces: {v!r}")
            if lab == "PERSON" and re.search(r"\d", v):
                problems.append(f"example {n}: PERSON contains digits: {v!r}")
            if lab == "PERSON" and re.match(r"(?i)(mr|mrs|ms|dr|shri|smt|sri)\.?\s", v):
                problems.append(f"example {n}: PERSON includes a title (put it outside the brackets): {v!r}")
            why = checksum_problem(lab, v)
            if why:
                problems.append(f"example {n}: {lab} {v!r} {why}; get valid invented ones with: bin/pahara fake-ids")
        rows.append({"text": text, "spans": spans})
    return rows, problems


def overlap_with(rows, path):
    """Examples in rows whose text also appears in another set (e.g. dev data)."""
    import os
    if not os.path.exists(path):
        return 0
    other = {r["text"] for r in parse(path)[0]}
    return sum(1 for r in rows if r["text"] in other)


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("check", "export"):
        print(__doc__)
        sys.exit(2)
    rows, problems = parse(sys.argv[2])
    c = Counter(lab for r in rows for *_, lab in r["spans"])
    neg = sum(1 for r in rows if not r["spans"])
    counts = " | ".join(f"{k} {v}" for k, v in sorted(c.items()) if k not in NOT_COVERED) or "no entities"
    gap = {k: v for k, v in c.items() if k in NOT_COVERED}
    if gap:
        counts += "\n   not detected by Pahara yet (reported separately): " + \
            " | ".join(f"{k} {v}" for k, v in sorted(gap.items()))
    print(f"{len(rows)} examples | {counts} | no-entity examples {neg} ({neg / max(1, len(rows)):.0%})")
    for p in problems:
        print("  !", p)
    if "blind" in sys.argv[2]:
        import glob
        import os
        here = os.path.dirname(os.path.abspath(sys.argv[2]))
        for dev in sorted(set(glob.glob(os.path.join(here, "*.md"))) - {os.path.abspath(sys.argv[2])}):
            if os.path.basename(dev) in ("README.md", "examples.md") or os.path.basename(dev).startswith("blind_testset"):
                continue
            n = overlap_with(rows, dev)
            if n:
                problems.append(f"{n} examples also appear in {os.path.basename(dev)}: a blind set must be new")
                print(f"  ! {n} examples also appear in {os.path.basename(dev)}: a blind set must be new")
    if sys.argv[1] == "export":
        allow = "--allow-warnings" in sys.argv
        if problems and not (allow and not any("blind set must be new" in p for p in problems)):
            print("fix the problems above first")
            sys.exit(1)
        out = [a for a in sys.argv[3:] if not a.startswith("--")][0]
        with open(out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
