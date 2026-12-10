"""Honorific rules: a safety net for names the model misses.

In Indian text a name is very often marked by an honorific or kinship word:
  before it:  Mr, Mrs, Ms, Dr, Shri, Smt, Sri, Kumari, Prof, Capt, Lt Col ...
  after it:   garu, ji, madam, sir, anna, akka, didi, bhai, aunty, uncle, babu ...
If such a word sits next to a word the model did not tag, tag it as PERSON.
Guards stop the rule on organisations and places ("Dr. Reddy's Laboratories",
"Sri Balaji Stores", "Shri Ram College").
"""
from __future__ import annotations

import re

TITLES = r"(?i:Mr|Mrs|Ms|Mx|Dr|Shri|Smt|Sri|Srimathi|Kumari|Kum|Prof|Capt|Maj|Lt\.?\s?Col|Col|Adv|Er|Late|Janab|Begum|Sardar)\.?"
PARTICLES = r"(?:garu|gariki|garini|ji|jee|madam|maam|ma'am|sir|saab|sahab|anna|akka|amma|appa|didi|di|bhai|bhaiya|aunty|uncle|babu|bhabhi|chechi|chetta)"
ORG_WORDS = {"laboratories", "labs", "pathlabs", "hospital", "hospitals", "clinic", "college", "school", "university",
             "stadium", "road", "marg", "nagar", "colony", "traders", "stores", "store", "jewellers", "sweets", "medicals",
             "pharmacy", "temple", "mandir", "masjid", "church", "bank", "group", "ltd", "limited", "pvt", "industries",
             "enterprises", "motors", "foods", "textiles", "trust", "foundation", "academy", "institute", "airport",
             "station", "park", "chowk", "bhavan", "hall", "auditorium", "memorial", "jayanti", "puja", "chaturthi"}
NAME_WORD = r"[A-Z][a-zA-Z'\-]+|[A-Z]{2,}"
# Title followed by 1-3 name words (initials like "P. S." allowed)
AFTER_TITLE = re.compile(rf"\b{TITLES}\s+((?:[A-Z]\.?\s){{0,3}}(?:{NAME_WORD})(?:\s+(?:{NAME_WORD})){{0,2}})")
# 1-2 words (any case) followed by a particle
BEFORE_PARTICLE = re.compile(rf"(?<![\w-])((?:[A-Za-z][a-z'\-]+\s){{0,1}}[A-Za-z][A-Za-z'\-]+)(?=[\s,-]+(?i:{PARTICLES})\b)")
STOP = {"the", "a", "an", "to", "for", "and", "or", "is", "are", "was", "my", "your", "our", "his", "her", "this", "that",
        "hi", "hello", "dear", "thanks", "ok", "pls", "please", "with", "from", "at", "in", "on", "of", "by", "ask", "tell",
        "call", "inform", "bro", "yes", "no", "haan", "nahi", "mera", "meri", "ka", "ki", "ke", "ko", "se", "ne", "hai",
        "nenu", "maa", "mee", "avar", "unka", "unki", "aap", "aapka", "madam", "sir", "good", "morning", "evening"}


def _guarded(text, end):
    nxt = re.match(r"[\s']*s?\s*([A-Za-z]+)", text[end:end + 30])
    return bool(nxt and nxt.group(1).lower() in ORG_WORDS)


def _covered(spans, s, e):
    return any(a < e and s < b for a, b, *_ in spans)


FORM_STOP = {"ADDR", "ADDRESS", "HNO", "H.NO", "NAME", "NM", "PAN", "DOB", "MOBILE", "PH", "PHONE", "CUST", "S/O", "W/O",
             "D/O", "R/O", "C/O", "NO", "AGE", "SEX", "EMAIL", "PIN", "A/C", "ACC", "ACCOUNT", "TEL", "MOB"}


def _cut_at_form_label(text, s, e):
    """Shorten a span at the first form field label: "P S GILL ADDR HNO" -> "P S GILL"."""
    pos = s
    for w in text[s:e].split(" "):
        if w.upper().rstrip(":") in FORM_STOP:
            return s, pos - 1 if pos > s else s
        pos += len(w) + 1
    return s, e


def _has_org_word(span_text):
    return any(w.lower().rstrip("'s").rstrip("'") in ORG_WORDS or w.lower() in ORG_WORDS for w in span_text.split())


def apply(text: str, spans: list) -> list:
    """Return spans plus PERSON spans found by the honorific rules."""
    added = []
    for m in AFTER_TITLE.finditer(text):
        s, e = _cut_at_form_label(text, *m.span(1))
        if e <= s:
            continue
        if _has_org_word(text[s:e]) or _guarded(text, e) or _covered(spans + added, s, e):
            continue  # "Dr. Reddy's Laboratories", "Sri Balaji Stores"
        added.append([s, e, "PERSON", 0.6])
    for m in BEFORE_PARTICLE.finditer(text):
        s, e = m.span(1)
        words = text[s:e].split()
        while words and words[0].lower() in STOP:  # trim leading function words
            s += len(words[0]) + 1
            words = words[1:]
        if len(words) == 2 and not (words[0][0].isupper() and words[1][0].isupper()):
            s += len(words[0]) + 1  # keep two words only if both look like a name ("Sathi Babu")
            words = words[1:]
        if words and _has_org_word(" ".join(words)):
            continue
        if not words or words[-1].lower() in STOP or _covered(spans + added, s, e):
            continue
        added.append([s, e, "PERSON", 0.55])
    return sorted(spans + added, key=lambda x: x[0])
