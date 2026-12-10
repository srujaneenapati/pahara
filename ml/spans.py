"""Shared helpers: BIO labels for tokens, decoding token predictions back to
character spans, and entity-level precision/recall/F1."""
from __future__ import annotations

import unicodedata

ENTITY_TYPES = ["PERSON", "ADDRESS"]
LABELS = ["O"] + [f"{p}-{t}" for t in ENTITY_TYPES for p in ("B", "I")]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}


def is_continuation(offsets, i, text):
    """True if token i continues the previous token's word (a word piece),
    e.g. "Jaya" + "nti". Punctuation after a word is not a continuation."""
    if i == 0:
        return False
    ps, pe = offsets[i - 1]
    s, e = offsets[i]
    if s == e or ps == pe or s != pe or s == 0:
        return False
    return _wordch(text[s - 1]) and _wordch(text[s])


def _wordch(c):
    """Letters, digits, and combining marks: Indian scripts write vowel signs
    and the virama as marks (the "ु" in "गुजरात"), which str.isalnum() rejects,
    so without this every Hindi/Tamil/... word was cut into pieces."""
    return c.isalnum() or unicodedata.category(c).startswith("M")


def bio_labels(offsets, spans, text=None):
    """Token labels for one example. offsets: [(start, end)] per token, (0, 0)
    for special tokens. Only the first piece of each word gets a label; the
    other pieces and special tokens get -100 (ignored by the loss), so the
    model makes one decision per word and can never tag half a word."""
    labels = []
    seen = set()
    for i, (s, e) in enumerate(offsets):
        if s == e or (text is not None and is_continuation(offsets, i, text)):
            labels.append(-100)
            continue
        mid = (s + e) / 2
        lab = "O"
        for i, (es, ee, t) in enumerate(spans):
            if es <= mid < ee:
                lab = "IGNORE" if t == "IGNORE" else ("I-" if i in seen else "B-") + t
                seen.add(i)
                break
        # IGNORE spans (e.g. place names in public NER data that does not mark
        # addresses) teach nothing either way: excluded from the loss
        labels.append(-100 if lab == "IGNORE" else LABEL2ID[lab])
    return labels


def decode(offsets, pred_ids, probs, text):
    """Turn per-token predictions into [start, end, type, score] char spans."""
    spans, cur = [], None
    in_word_of_span = False  # is the current word part of the open span?
    for i, ((s, e), pid, p) in enumerate(zip(offsets, pred_ids, probs)):
        if s == e:
            continue
        if is_continuation(offsets, i, text):
            # word pieces follow the decision made on the word's first piece
            if cur and in_word_of_span:
                cur[1] = e
            continue
        lab = LABELS[pid]
        in_word_of_span = lab != "O"
        if lab == "O":
            if cur:
                spans.append(cur)
                cur = None
            continue
        bio, t = lab.split("-", 1)
        if cur and cur[2] == t and bio == "I":
            cur[1], cur[3] = e, cur[3] + [p]
        else:
            if cur:
                spans.append(cur)
            cur = [s, e, t, [p]]
    if cur:
        spans.append(cur)
    # A person's name never continues onto the next line ("RAJA\nGIVEN NAME").
    split = []
    for s, e, t, ps in spans:
        if t == "PERSON" and "\n" in text[s:e]:
            pos = s
            for part in text[s:e].split("\n"):
                if part.strip():
                    split.append([pos, pos + len(part), t, ps])
                pos += len(part) + 1
        else:
            split.append([s, e, t, ps])
    spans = split
    out = []
    for s, e, t, ps in spans:
        while e > s and text[e - 1] in " ,.;:-":
            e -= 1
        while s < e and text[s] in " ,.;:-":  # e.g. "- NO 5 PERIYAR STREET" after "SUNDARAM "
            s += 1
        if e > s:
            out.append([s, e, t, sum(ps) / len(ps)])
    return out


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def score(gold_rows, pred_rows):
    """Entity-level metrics. 'strict' needs exact boundaries and type;
    'overlap' counts a prediction as correct if it overlaps a gold span of the
    same type (what matters for redaction: the value gets hidden)."""
    res = {}
    for mode in ("strict", "overlap"):
        counts = {t: [0, 0, 0] for t in ENTITY_TYPES}
        for gold, pred in zip(gold_rows, pred_rows):
            used = set()
            for ps, pe, pt, *_ in pred:
                hit = None
                for i, (gs, ge, gt) in enumerate(gold):
                    if i in used or gt != pt:
                        continue
                    if (mode == "strict" and gs == ps and ge == pe) or (mode == "overlap" and ps < ge and gs < pe):
                        hit = i
                        break
                if hit is None:
                    counts[pt][1] += 1
                else:
                    used.add(hit)
                    counts[pt][0] += 1
            for i, (_, _, gt) in enumerate(gold):
                if i not in used:
                    counts[gt][2] += 1
        res[mode] = {t: prf(*c) for t, c in counts.items()}
        tot = [sum(c[i] for c in counts.values()) for i in range(3)]
        res[mode]["ALL"] = prf(*tot)
    return res


def format_scores(res, title=""):
    lines = [title] if title else []
    lines.append(f"{'':10} {'strict P':>9} {'R':>6} {'F1':>6}   {'overlap P':>9} {'R':>6} {'F1':>6}")
    for t in ENTITY_TYPES + ["ALL"]:
        s, o = res["strict"][t], res["overlap"][t]
        lines.append(f"{t:10} {s[0]:9.3f} {s[1]:6.3f} {s[2]:6.3f}   {o[0]:9.3f} {o[1]:6.3f} {o[2]:6.3f}")
    return "\n".join(lines)
