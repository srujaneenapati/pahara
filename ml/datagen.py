"""Generate synthetic training data for PERSON and ADDRESS detection in
Indian business text: support chats, loan and KYC forms, emails, delivery
notes, HR and clinic messages, including code-mixed Hinglish/Tenglish and
lower-case chat style.

Hard negatives teach what NOT to tag: company names that contain a person's
name ("Dr. Reddy's Laboratories", "Lakshmi Machine Works"), city-only
mentions ("our Hyderabad office") and generic words.

The test split uses first and last names held out from training, so its
score measures generalisation to names the model has never seen.

    python ml/datagen.py --out ml/data --train 20000 --dev 1000 --test 1000
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re

from names import (BUILDINGS, CITIES, FAMOUS, FESTIVALS, FIRST, GENERIC_PLACES, LANDMARKS, LAST, NAME_PREFIXES, NAMED_THINGS,
                   NORTHEAST, ORGS, PLACE_PHRASES, SHOPS, STREETS, TITLES, UNITS_EXTRA, VILLAGES,
                   WORDY_NAMES, FORM_LABELS_PERSON, FORM_LABELS_REL, FORM_LABELS_ADDR, FORM_FILLERS, RANKS,
                   NAME_PARTICLES, DEITIES, DEITY_ITEMS, CLINIC_BRANDS, LANDMARK_LOCAL)

REGION_WEIGHTS = {"north": 3, "telugu": 3, "tamil": 2, "kannada_malayalam": 2, "east_west": 2, "punjabi": 1,
                  "muslim": 2, "christian": 1}


def split_names(holdout: float, seed: int = 7):
    """Deterministically hold out a fraction of every name list for the test split."""
    rng = random.Random(seed)
    train_first, test_first, train_last, test_last = {}, {}, {}, {}
    for region, by_g in FIRST.items():
        train_first[region], test_first[region] = {}, {}
        for g, names in by_g.items():
            names = sorted(set(names))
            rng.shuffle(names)
            k = max(1, int(len(names) * holdout))
            test_first[region][g], train_first[region][g] = names[:k], names[k:]
    for region, names in LAST.items():
        names = sorted(set(names))
        rng.shuffle(names)
        k = max(1, int(len(names) * holdout))
        test_last[region], train_last[region] = names[:k], names[k:]
    return (train_first, train_last), (test_first, test_last)


class Gen:
    def __init__(self, rng: random.Random, first, last, buildings):
        self.r, self.first, self.last, self.buildings = rng, first, last, buildings

    def region(self):
        regions = list(REGION_WEIGHTS)
        return self.r.choices(regions, weights=[REGION_WEIGHTS[x] for x in regions])[0]

    def name(self) -> tuple[str, str]:
        """Returns (title_prefix, name). The title is not part of the span."""
        r = self.r
        if r.random() < 0.05:  # Northeast/Himalayan single or two-part names
            n = r.choice(NORTHEAST) if r.random() < 0.6 else f"{r.choice(NORTHEAST)} {r.choice(NORTHEAST)}"
            return (r.choice(TITLES) + " " if r.random() < 0.1 else ""), (n.lower() if r.random() < 0.15 else n)
        reg = self.region()
        g = r.choice(["m", "f"])
        f = r.choice(self.first[reg][g])
        l = r.choice(self.last[reg])
        if reg == "punjabi" and r.random() < 0.6:
            l = "Kaur" if g == "f" else "Singh"
        x = r.random()
        if x < 0.40:
            n = f"{f} {l}"
        elif x < 0.55:
            n = f
        elif x < 0.63:
            n = f"{l[0]}. {f}" if reg in ("tamil", "telugu") else f"{f[0]}. {l}"
        elif x < 0.70:
            m = r.choice(self.first[reg][g])
            n = f"{f} {m} {l}" if m != f else f"{f} {l}"
        elif x < 0.75:
            n = f"{l} {f}"
        elif x < 0.80:
            n = l
        else:
            n = f"{f} {l}"
        if reg == "muslim" and r.random() < 0.25:
            n = f"{r.choice(NAME_PREFIXES[:3])} {n}"  # "Sk. Abdul Kalam", "Md. Irfan"
        y = r.random()
        if y < 0.15:
            n = n.lower()
        elif y < 0.18:
            n = n.upper()
        title = ""
        if r.random() < 0.15:
            title = r.choice(TITLES) + " "
        return title, n

    def pin(self, prefix):
        return prefix + f"{self.r.randint(0, 99):03d}"

    def unit(self):
        r = self.r
        a, b, c = r.randint(1, 20), r.randint(1, 999), r.randint(1, 300)
        return r.choice([f"Flat No. {r.randint(101, 1504)}", f"Flat {r.randint(101, 1504)}", f"H.No. {a}-{b}-{c}",
                         f"H.No {a}-{b}", f"Door No. {a}-{c}", f"Plot No. {r.randint(1, 400)}", f"#{r.randint(1, 999)}",
                         f"House No. {r.randint(1, 500)}", f"{r.randint(1, 99)}/{r.randint(1, 30)}",
                         f"{r.choice('ABCDE')}-{r.randint(101, 1204)}", f"Villa {r.randint(1, 200)}"])

    def address(self) -> str:
        r = self.r
        city, state, pfx, locs = r.choice(CITIES)
        loc = r.choice(locs)
        u, b, s = self.unit(), r.choice(self.buildings), r.choice(STREETS)
        pin = self.pin(pfx)
        sep = r.choice([" - ", " ", ", "])
        forms = [
            f"{u}, {b}, {s}, {loc}, {city}{sep}{pin}",
            f"{u}, {s}, {loc}, {city}, {state} {pin}",
            f"{u}, {b}, {loc}, {city}",
            f"{u}, {s}, {r.choice(LANDMARKS)}, {loc}, {city}{sep}{pin}",
            f"{u} {b} {loc} {city} {pin}",
            f"{u}, {loc}, {city}{sep}{pin}",
            f"{b}, {u}, {s}, {loc}, {city}",
            f"{u}, {s}, {loc}",
        ]
        k, n = r.randint(1, 20), r.randint(1, 400)
        extra = r.choice(UNITS_EXTRA).format(n=n, k=k, L=r.choice("ABCDEFGH"), shop=r.choice(SHOPS))
        village, mandal, district, vstate = r.choice(VILLAGES)
        forms += [
            f"{r.choice(LANDMARKS).lower().replace('opposite', 'opp.')}, {extra}, {loc}, {city}, {state} {pin}",
            f"{extra}, {loc}, {city}",
            f"{extra}, {s}, {city}{sep}{pin}",
            f"H.No. {r.randint(1, 20)}-{r.randint(1, 200)}, Village {village}, Mandal {mandal}, {district}, {vstate} {pin}",
            f"Door No {r.randint(1, 99)} {s.upper()} {city.upper()}",
            f"{r.choice(LANDMARK_LOCAL)} {r.choice(['rendo illu', 'first house', 'yellow house', 'blue gate', 'mudo illu'])}, {village}",
            f"d.no {r.randint(1, 20)}-{r.randint(1, 99)}/{r.randint(1, 9)} {r.choice(LANDMARK_LOCAL)} {village.lower()} vill {mandal.lower()} mdl",
            f"{r.randint(1, 99)} {r.choice(['2nd main', '4th cross', '1st block'])} {loc} {r.choice(LANDMARK_LOCAL)}",
            f"HNO {r.randint(100, 3000)} SEC {r.randint(1, 50)}{r.choice('ABCD')} {city.upper()[:3]}",
            f"Qtr {r.randint(1, 99)}/{r.choice('ABC')} Railway Colony {city}",
        ]
        a = r.choice(forms)
        if r.random() < 0.06:
            a = a.upper()
        elif r.random() < 0.12:
            a = a.lower().replace("hyderabad", r.choice(["hyd", "hyderabad"])).replace("bengaluru", r.choice(["blr", "bangalore"]))
        return a

    def phone(self):
        return self.r.choice(["+91 ", "", "0"]) + f"{self.r.randint(6, 9)}{self.r.randint(0, 999999999):09d}"

    def pan(self):
        L = "ABCDEFGHJKLMNPQRSTUVWXYZ"
        r = self.r
        return "".join(r.choice(L) for _ in range(3)) + "P" + r.choice(L) + f"{r.randint(0, 9999):04d}" + r.choice(L)

    def upi(self, name=""):
        base = re.sub(r"[^a-z]", "", name.lower())[:10] or "user"
        return f"{base}{self.r.randint(1, 99)}@{self.r.choice(['okaxis', 'ybl', 'paytm', 'oksbi', 'okicici'])}"

    def amount(self):
        return self.r.choice(["Rs ", "Rs. ", "₹", "INR "]) + f"{self.r.randint(1, 500) * 100:,}"

    def date(self):
        months = ["Jan", "Feb", "March", "April", "May", "June", "July", "Aug", "Sept", "Oct", "Nov", "Dec"]
        return self.r.choice([f"{self.r.randint(1, 28)} {self.r.choice(months)}", f"{self.r.randint(1, 28)}/{self.r.randint(1, 12)}/2026",
                              "tomorrow", "next Monday", "last week"])


# {P}, {P2} person; {A} address; {O} org; {C} generic place; {PH} phone; {PAN}; {UPI}; {AMT}; {D} date; {N} number
TEMPLATES = [
    # support / banking
    "Hi, this is {P}. My refund of {AMT} for order #{N} has not come yet.",
    "Customer {P} (phone {PH}) called about a failed UPI payment to {UPI}.",
    "Please update the communication address for {P} to {A}.",
    "Account holder: {P}\nPAN: {PAN}\nAddress: {A}\nMobile: {PH}",
    "Name: {P}\nAddress: {A}",
    "{P} wants to close the loan account and collect the NOC from the {C} branch.",
    "Dear {P}, your loan of {AMT} has been approved by {O}. EMI starts {D}.",
    "KYC pending for {P}. Address proof shows {A} but the application says {A2}.",
    "Escalation: {P} says {O} debited {AMT} twice on {D}.",
    "Spoke to {P} and {P2}; both want the joint account statement sent to {A}.",
    "Co-applicant {P2} has the same address as the applicant {P}: {A}.",
    "Customer {P} visited the {C} branch and asked for a cheque book.",
    "Please verify the guarantor {P}, residing at {A}, before disbursement.",
    # delivery / e-commerce
    "Deliver to {P}, {A}. Call {PH} before arriving.",
    "Delivery failed: {P} not available at {A}. Reschedule for {D}.",
    "Shipping address: {A}\nRecipient: {P}\nPhone: {PH}",
    "The parcel for {P} was left with the security guard at {A}.",
    "Return pickup scheduled from {A} on {D} for customer {P}.",
    # email / letters
    "Dear {P},\n\nThank you for contacting {O}. We have received your request regarding the address change to {A}.\n\nRegards,\n{P2}",
    "Hi {P}, please find attached the invoice for {AMT}. Let me know if {A} is still the billing address. Thanks, {P2}",
    "To,\n{P}\n{A}\n\nSubject: Renewal of policy",
    "From: {P2}\nTo: {P}\nSubject: Site visit at {A}\n\nCan we meet {D} at 11?",
    # HR
    "Offer letter for {P}: joining date {D}, location {C}. Send a copy to {A}.",
    "Employee {P} has updated their emergency contact to {P2} ({PH}).",
    "Background check: {P} lived at {A} from 2019 to 2023.",
    "Please process the relocation allowance for {P}, who is moving to {A}.",
    # healthcare
    "Patient {P}, age {AGE}, reported fever for 3 days. Lives at {A}. Referred by {TITLE2}{P2}.",
    "Appointment confirmed for {P} with {TITLE2}{P2} on {D}.",
    "Home sample collection for {P} at {A}, slot 7-9 am.",
    "Discharge summary for {P}: follow up with {TITLE2}{P2} after two weeks.",
    # code-mixed Hinglish
    "Bhai mera naam {P} hai, delivery {A} pe karni hai.",
    "Sir {P} ka refund abhi tak nahi aaya, {D} se wait kar rahe hain.",
    "Mera address change karna hai, naya address hai {A}.",
    "{P} ji ne bola ki payment {UPI} pe kar do.",
    "Haan, {P} ka ghar {A} mein hai, wahan bhej do.",
    "Madam {P} ko call karo, unka number {PH} hai.",
    # code-mixed Tenglish
    "Nenu {P}, maa address {A}. Order inka raaledu.",
    "Sir, {P} garu refund gurinchi call chesaru.",
    "Maa intlo evaru leru, {A} lo parcel security ki ivvandi. - {P}",
    "{P} ki loan approve ayyindi, documents {A} ki pampandi.",
    # lowercase chat
    "hi i am {P}, my order is not delivered to {A}",
    "plz update address {A} for {P}",
    "{P} here. card blocked, pls help",
    # greetings and single names in varied positions
    "hey {P} can u check if the refund for order {N} went thru",
    "hi {P}, pls call me back",
    "Thanks {P}! Will update you once {P2} approves.",
    "Ticket raised by {P}, assigned to {P2}.",
    "Can someone from billing call back {P}? Waiting since morning.",
    "As discussed with {TITLE3}{P}, the documents are ready.",
    "Father's name: Late {TITLE4}{P}",
    "{P} and {P2} have both resigned.",
    "ok so {P} said she will come tmrw",
    "The new joinee {P} needs a laptop by Monday.",
    "Pickup from {A} at 4 pm.",
    "pls send the kit to {A}",
    "Address for correspondence - {A}",
    "{P} - {A}",
    "{P} applied for the gold loan at the {C} branch.",
    "Customer says the delivery boy left the parcel at {A}.",
    "Ship it to my mom's place: {A}",
    # negatives mixed with positives
    "{P} works at {O} in {C}.",
    "{P} from {O} will visit the {C} office {D}.",
    "{P} will be working from {CP} next week.",
]

NEGATIVE_TEMPLATES = [
    "{NT} bookings are open for the weekend.",
    "The {FEST} offer ends on Sunday.",
    "Our {C} store will stay open late for {FEST}.",
    "Meet me at {NT} at 5.",
    "A documentary on {FAMOUS} releases next week.",
    "The {FEST} holiday falls on a Thursday this year.",
    "{O} will sponsor the event at {NT}.",
    "Send the contract to {O} in {C}.",
    "Visit our store at {NT} for the sale.",
    "{O} reported a 12% rise in quarterly profit.",
    "The {C} branch of {O} will be closed on {D}.",
    "Please share the GST invoice from {O} for {AMT}.",
    "Our {C} team handles all escalations from {C2}.",
    "Please send the files to {CP} by {D}.",
    "{CP} is closed for maintenance on {D}.",
    "The audit at {CP} found no issues.",
    "The meeting about the {O} integration is moved to {D}.",
    "Customer reported a failed payment of {AMT}; reference number {N}.",
    "Branch timings in {C}: 10 am to 4 pm, Monday to Saturday.",
    "Shares of {O} and {O2} rose today.",
    "Delivery partners in {C} are delayed due to rain.",
    "Please raise a ticket with {O} support; ETA is {D}.",
    "The warehouse in {C} has 4,200 units in stock.",
    "Diwali offer: 10% cashback on {O} cards till {D}.",
]


def fill(template: str, g: Gen):
    text, spans = "", []
    pos = 0
    p2 = None
    for m in re.finditer(r"\{([A-Z0-9]+)\}", template):
        text += template[pos:m.start()]
        slot = m.group(1)
        val, label = "", None
        if slot in ("P", "P2"):
            title, val = g.name()
            if slot == "P2":
                p2 = val
            text += title
            label = "PERSON"
        elif slot in ("A", "A2"):
            val, label = g.address(), "ADDRESS"
        elif slot in ("O", "O2"):
            val = g.r.choice(ORGS)
        elif slot in ("C", "C2"):
            val = g.r.choice(GENERIC_PLACES)
        elif slot == "CP":
            val = g.r.choice(PLACE_PHRASES)
        elif slot == "PH":
            val = g.phone()
        elif slot == "PAN":
            val = g.pan()
        elif slot == "UPI":
            val = g.upi(g.name()[1])
        elif slot == "AMT":
            val = g.amount()
        elif slot == "D":
            val = g.date()
        elif slot == "N":
            val = str(g.r.randint(10000, 9999999))
        elif slot == "AGE":
            val = str(g.r.randint(2, 90))
        elif slot == "TITLE2":
            val = g.r.choice(["Dr. ", "Dr "])
        elif slot == "TITLE3":
            val = g.r.choice(["Mr. ", "Mrs. ", "Ms. ", "Dr. ", "Sri ", ""])
        elif slot == "TITLE4":
            val = g.r.choice(["Shri ", "Smt. ", "Sri ", ""])
        elif slot == "NT":
            val = g.r.choice(NAMED_THINGS).format(n=g.r.choice(FAMOUS + [g.name()[1].title()]))
        elif slot == "FEST":
            val = g.r.choice(FESTIVALS)
        elif slot == "FAMOUS":
            val = g.r.choice(FAMOUS)
        start = len(text)
        text += val
        if label:
            spans.append([start, len(text), label])
        pos = m.end()
    text += template[pos:]
    return text, spans


class Builder:
    """Build text piece by piece while recording entity spans."""
    def __init__(self):
        self.text, self.spans = "", []

    def add(self, s, label=None):
        if label and s:
            self.spans.append([len(self.text), len(self.text) + len(s), label])
        self.text += s
        return self


def form_example(g: Gen):
    """Multi-line KYC/loan/insurance form: field labels are never entities."""
    r, b = g.r, Builder()
    upper = r.random() < 0.6
    sep = r.choice([": ", ":", " - ", " "])
    nl = "\n" if r.random() < 0.8 else "  "
    lines = [("person", r.choice(FORM_LABELS_PERSON), g.name()[1])]
    middle = []
    if r.random() < 0.7:
        x = r.random()
        rank = (r.choice(RANKS) + " ") if x < 0.15 else ("Late " if x < 0.3 else "")
        middle.append(("rel", r.choice(FORM_LABELS_REL), (rank, g.name()[1])))
    for _ in range(r.randint(0, 2)):
        middle.append(("filler", r.choice(FORM_FILLERS), None))
    if r.random() < 0.3:
        middle.append(("filler", "EMPLOYER" + sep + r.choice(ORGS), None))
    r.shuffle(middle)
    lines += middle + [("addr", r.choice(FORM_LABELS_ADDR), g.address())]
    if r.random() < 0.4:
        lines.append(("filler", "PAN" + sep + g.pan(), None))
    for i, (kind, label, val) in enumerate(lines):
        if i:
            b.add(nl)
        if kind == "filler":
            b.add(label.upper() if upper else label)
            continue
        b.add((label.upper() if upper else label) + sep)
        if kind == "rel":
            rank, nm = val
            b.add(rank.upper() if upper else rank)
            b.add(nm.upper() if upper else nm, "PERSON")
        elif kind == "person":
            b.add(val.upper() if upper else val, "PERSON")
        else:
            v = val.upper() if upper else val
            if r.random() < 0.3:  # address split across lines
                v = v.replace(", ", "\n", 2)
            b.add(v, "ADDRESS")
    return b


def wordy_example(g: Gen):
    """A name that is also an ordinary word, used both ways in one message."""
    r, b = g.r, Builder()
    name, uses = r.choice(list(WORDY_NAMES.items()))
    use = r.choice(uses)
    nm = name.lower() if r.random() < 0.3 else name
    pre = r.choice(["", "Is ", "Ask ", "pls tell ", "Your agent ", "My friend ", "hi this is ", "Ref: ", "Dear "])
    mid = r.choice([" said ", " promised ", " is on leave, ", " will call. ", " from your team says ", ", ",
                    " ka order cancel karo, ", " garu chepparu ", " is checking. "])
    particle = r.choice(NAME_PARTICLES) if r.random() < 0.3 else ""
    if r.random() < 0.5:
        b.add(pre).add(nm, "PERSON").add(particle).add(mid).add(use)
    else:
        b.add(use[0].upper() + use[1:] + ". ").add(pre).add(nm, "PERSON").add(particle).add(mid.rstrip(", ."))
    if r.random() < 0.3:
        b.add(", ").add(r.choice(["call me back. ", "deliver to "]))
        if b.text.endswith("deliver to "):
            b.add(g.address(), "ADDRESS")
    return b


def particle_example(g: Gen):
    """Names followed by Indian-language particles; addresses after a comma."""
    r, b = g.r, Builder()
    n1, n2 = g.name()[1], g.name()[1]
    style = r.randint(0, 3)
    if style == 0:
        b.add(n1, "PERSON").add(r.choice([" garu intlo leru, parcel ", " garu ledu, "]))
        b.add(n2, "PERSON").add(r.choice([" gariki ivvandi, ", " ki ivvandi, "])).add(g.address(), "ADDRESS")
    elif style == 1:
        b.add(n1, "PERSON").add(r.choice([" anna kitta kudunga, avar illana ", " kitta kudunga, illana "]))
        b.add(n2, "PERSON").add(r.choice(["-ku call pannunga", "-kitta sollunga"]))
    elif style == 2:
        b.add(n1, "PERSON").add(r.choice([" avrige courier kodi, ", " avarige kodi, "])).add(g.address(), "ADDRESS")
    else:
        b.add(r.choice(["c/o ", "C/O ", "care of "])).add(n1, "PERSON").add(", ").add(g.address(), "ADDRESS")
    return b


def misc_example(g: Gen):
    """Inverted names in email headers, medical shorthand, ranks, deities, clinic brands."""
    r, b = g.r, Builder()
    n = g.name()[1]
    parts = n.split(" ")
    style = r.randint(0, 4)
    if style == 0 and len(parts) >= 2:
        n2 = g.name()[1].split(" ")
        b.add("From: ").add(f"{' '.join(parts[1:])}, {parts[0]}", "PERSON").add(" <someone@example.in>\nTo: ")
        b.add(f"{' '.join(n2[1:])}, {n2[0]}" if len(n2) >= 2 else n2[0], "PERSON")
        b.add("\n" + r.choice(["Pls approve.", "Noted.", "See attached."]))
    elif style == 1:
        b.add(r.choice(["Pt ", "B/O ", "Patient ", ""])).add(n, "PERSON")
        b.add(f" {r.randint(1, 90)}{r.choice('MF')} " + r.choice(["k/c/o DM, HTN", "post op day 2", "fever x 3 days", "fasting"]))
        b.add(". Ref Dr. ").add(g.name()[1].split(" ")[-1], "PERSON")
    elif style == 2:
        b.add(r.choice(["I ordered ", "Send one "])).add(f"{r.choice(DEITIES)} {r.choice(DEITY_ITEMS)}")
        b.add(r.choice([" but got the wrong one. ", ". "])).add(r.choice(["- ", "Thanks, ", ""])).add(n, "PERSON")
    elif style == 3:
        b.add(r.choice(["Reports from ", "Booked a test at ", "Bill from "])).add(r.choice(CLINIC_BRANDS))
        if r.random() < 0.5:
            b.add(" for ").add(n, "PERSON")
        b.add(".")
    else:
        b.add(r.choice(["Informed ", "Spoke to ", "W/O "])).add(r.choice(RANKS) + " ").add(n, "PERSON")
    return b


def make(n: int, g: Gen, neg_ratio: float = 0.2):
    out = []
    for _ in range(n):
        x = g.r.random()
        if x < 0.12:
            b = form_example(g)
        elif x < 0.20:
            b = wordy_example(g)
        elif x < 0.26:
            b = particle_example(g)
        elif x < 0.32:
            b = misc_example(g)
        else:
            t = g.r.choice(NEGATIVE_TEMPLATES) if g.r.random() < neg_ratio else g.r.choice(TEMPLATES)
            b = Builder()
            b.text, b.spans = fill(t, g)
        out.append({"text": b.text, "spans": [sp for sp in b.spans if sp[1] > sp[0]]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ml/data")
    ap.add_argument("--train", type=int, default=20000)
    ap.add_argument("--dev", type=int, default=1000)
    ap.add_argument("--test", type=int, default=1000)
    ap.add_argument("--holdout", type=float, default=0.2, help="fraction of names reserved for the test split")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    (trf, trl), (tef, tel) = split_names(a.holdout)
    bsplit = int(len(BUILDINGS) * (1 - a.holdout))
    splits = {
        "train": (Gen(random.Random(a.seed), trf, trl, BUILDINGS[:bsplit]), a.train),
        "dev": (Gen(random.Random(a.seed + 1), trf, trl, BUILDINGS[:bsplit]), a.dev),
        "test": (Gen(random.Random(a.seed + 2), tef, tel, BUILDINGS[bsplit:]), a.test),
    }
    for name, (g, n) in splits.items():
        rows = make(n, g)
        with open(os.path.join(a.out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_ent = sum(len(r["spans"]) for r in rows)
        print(f"{name}: {n} examples, {n_ent} entities -> {a.out}/{name}.jsonl")


if __name__ == "__main__":
    main()
