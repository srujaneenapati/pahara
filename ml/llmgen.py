"""Generate natural-sounding training messages with a local LLM (Ollama).

Templates taught the model our sentence patterns, not names. Here the LLM
writes free-form messages, but WE choose the names and addresses (from the
diverse inventory in datagen.py) and tell the LLM to include them verbatim.
Labels stay exact: a message is kept only if every given entity appears
character for character, and it is discarded if the LLM refuses or adds names
we did not give it.

    ollama pull llama3.2
    python ml/llmgen.py --out ml/data/llm.jsonl --n 2000            # resumable: appends
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from datagen import Gen, split_names  # noqa: E402
from names import BUILDINGS, CLINIC_BRANDS, DEITIES, FESTIVALS, GENERIC_PLACES, ORGS, FAMOUS, WORDY_NAMES  # noqa: E402

DOMAINS = ["a bank customer-support chat", "a loan or KYC follow-up", "a food or parcel delivery instruction",
           "an e-commerce return or refund complaint", "an internal email between colleagues", "an HR message",
           "a clinic or hospital note", "a WhatsApp message to a shopkeeper", "an insurance claim message",
           "a property rental message", "a school fee query", "a telecom complaint", "a courier pickup request"]
STYLES = ["formal English", "casual English", "all lower-case WhatsApp style with abbreviations", "Hinglish (Hindi in Latin letters mixed with English)",
          "Tenglish (Telugu in Latin letters mixed with English)", "Tanglish (Tamil in Latin letters mixed with English)",
          "Kanglish (Kannada in Latin letters mixed with English)", "Indian English with small typos", "short and angry",
          "polite and long-winded"]
NEG_TOPICS = ["a festival offer", "a branch holiday", "a stock or medicine shortage", "a company announcement",
              "a delivery delay in a city", "a product comparison", "an app outage", "a price change"]

REFUSAL = re.compile(r"(?i)\b(i can(no|')t|i am unable|i'm unable|i won't|as an ai|cannot (help|assist|create|write))")


def chat(url, model, prompt, temperature, timeout=120):
    import urllib.request

    body = json.dumps({"model": model, "temperature": temperature, "max_tokens": 220,
                       "messages": [{"role": "system", "content": "You write realistic messages exactly as instructed. "
                                     "Output only the message itself: no title, no quotes, no explanation."},
                                    {"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"].strip().strip('"')


def find_all(text, value):
    """All occurrences of value in text, matched as whole words."""
    out = []
    for m in re.finditer(re.escape(value), text):
        s, e = m.start(), m.end()
        if (s == 0 or not text[s - 1].isalnum()) and (e == len(text) or not text[e].isalnum()):
            out.append([s, e])
    return out


def label(text, entities):
    """Spans for every given entity, or None if any entity is missing."""
    spans = []
    for value, typ in entities:
        hits = find_all(text, value)
        if not hits:
            return None
        spans += [[s, e, typ] for s, e in hits]
    spans.sort()
    for a, b in zip(spans, spans[1:]):
        if b[0] < a[1]:
            return None  # overlapping entities: ambiguous, skip
    return spans


def extra_names(text, entities, known_names):
    """Capitalised words that look like names from our inventory but were not given."""
    given = " ".join(v for v, _ in entities)
    return [w for w in re.findall(r"\b[A-Z][a-z]{2,}\b", text) if w in known_names and w not in given]


def make_prompt(g: Gen, r: random.Random):
    if r.random() < 0.2:
        thing = r.choice([r.choice(ORGS), r.choice(GENERIC_PLACES), r.choice(FESTIVALS), r.choice(CLINIC_BRANDS),
                          f"{r.choice(DEITIES)} idol", f"{r.choice(FAMOUS)} Stadium"])
        prompt = (f"Write one short message ({r.choice(STYLES)}) about {r.choice(NEG_TOPICS)}. Mention \"{thing}\". "
                  "Do NOT mention any person's name, any postal address, phone number or email.")
        return prompt, []
    ents = []
    n_people = r.choices([1, 2], weights=[3, 1])[0]
    for _ in range(n_people):
        ents.append((g.name()[1], "PERSON"))
    if r.random() < 0.55:
        ents.append((g.address(), "ADDRESS"))
    listed = "\n".join(f"- {'person' if t == 'PERSON' else 'address'}: {v}" for v, t in ents)
    prompt = (f"Write one realistic message: {r.choice(DOMAINS)}, written in {r.choice(STYLES)}, under 60 words.\n"
              f"It must contain each of these exactly as written (same spelling and capitalisation):\n{listed}\n"
              "Do not add any other names of people. Do not add any other address.")
    return prompt, ents


FOCUS_STYLES = ["all lower-case WhatsApp style with abbreviations", "Hinglish (Hindi in Latin letters mixed with English)",
                "Tenglish (Telugu in Latin letters mixed with English)", "Tanglish (Tamil in Latin letters mixed with English)",
                "Kanglish (Kannada in Latin letters mixed with English)", "Bengali in Latin letters mixed with English",
                "a terse support-agent note", "casual English with typos"]
HONORIFICS = ["garu", "ji", "madam", "sir", "anna", "akka", "didi", "bhai", "aunty", "uncle", "babu"]


def make_focus_prompt(g: Gen, r: random.Random):
    """Names the model still misses: names that are ordinary words, lower-case
    chat, code-mixed text, names followed by honorifics."""
    ents, extra = [], ""
    if r.random() < 0.4:
        word, uses = r.choice(list(WORDY_NAMES.items()))
        ents.append((word, "PERSON"))
        extra = (f" Also use the ordinary word \"{word.lower()}\" somewhere in lower case in its normal meaning "
                 f"(e.g. \"{r.choice(uses).lower()}\"), but never at the start of a sentence.")
    else:
        name = g.name()[1]
        if r.random() < 0.4:
            name = name.lower()
        ents.append((name, "PERSON"))
    if r.random() < 0.3:
        ents.append((g.name()[1], "PERSON"))
    if r.random() < 0.3:
        ents.append((g.address(), "ADDRESS"))
    hon = f" Refer to the first person with the honorific \"{r.choice(HONORIFICS)}\" after the name." if r.random() < 0.4 else ""
    listed = "\n".join(f"- {'person' if t == 'PERSON' else 'address'}: {v}" for v, t in ents)
    prompt = (f"Write one realistic message: {r.choice(DOMAINS)}, written in {r.choice(FOCUS_STYLES)}, under 50 words.\n"
              f"It must contain each of these exactly as written (same spelling and capitalisation):\n{listed}\n"
              f"Do not add any other names of people. Do not add any other address.{hon}{extra}")
    return prompt, ents


def sentence_start_clash(text, ents):
    """A word-name at the start of a sentence is ambiguous with the ordinary
    word ("Hope it reaches"): skip such examples."""
    for v, t in ents:
        if t == "PERSON" and v in WORDY_NAMES:
            for s, _ in find_all(text, v):
                if s == 0 or re.search(r"[.!?\n]\s*$", text[:s]):
                    return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ml/data/llm.jsonl")
    ap.add_argument("--n", type=int, default=2000, help="how many examples to keep")
    ap.add_argument("--url", default="http://localhost:11434/v1")
    ap.add_argument("--model", default="llama3.2")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--focus", choices=["general", "names"], default="general",
                    help="names: target the names the model still misses (word-names, lower-case, code-mixed)")
    a = ap.parse_args()

    (trf, trl), _ = split_names(0.2)  # same held-out split as datagen: test names never appear here
    r = random.Random(a.seed + sum(1 for _ in open(a.out)) if os.path.exists(a.out) else a.seed)
    g = Gen(r, trf, trl, BUILDINGS[:int(len(BUILDINGS) * 0.8)])
    known = {n for reg in trf.values() for gl in reg.values() for n in gl} | {n for l in trl.values() for n in l}
    have = sum(1 for _ in open(a.out)) if os.path.exists(a.out) else 0
    stats = {"kept": have, "missing_entity": 0, "refused": 0, "extra_names": 0, "error": 0}
    t0 = time.time()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a", encoding="utf-8") as f:
        while stats["kept"] < a.n:
            prompt, ents = make_focus_prompt(g, r) if a.focus == "names" else make_prompt(g, r)
            try:
                text = chat(a.url, a.model, prompt, a.temperature)
            except Exception as e:
                stats["error"] += 1
                print("request failed:", e)
                if stats["error"] > 20:
                    sys.exit("too many errors: is Ollama running? (ollama serve / ollama pull llama3.2)")
                time.sleep(2)
                continue
            if REFUSAL.search(text):
                stats["refused"] += 1
                continue
            spans = label(text, ents)
            if spans is None:
                stats["missing_entity"] += 1
                continue
            if extra_names(text, ents, known):
                stats["extra_names"] += 1
                continue
            if sentence_start_clash(text, ents):
                stats["missing_entity"] += 1
                continue
            f.write(json.dumps({"text": text, "spans": spans, "source": "llm"}, ensure_ascii=False) + "\n")
            f.flush()
            stats["kept"] += 1
            if stats["kept"] % 50 == 0:
                rate = (stats["kept"] - have) / (time.time() - t0)
                print(f"kept {stats['kept']}/{a.n} | {rate * 60:.0f}/min | rejected: {stats}", flush=True)
    print("done:", stats)


if __name__ == "__main__":
    main()
