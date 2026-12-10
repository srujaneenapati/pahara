# Writing the hand-labelled test sets

There are **two** hand-written sets, and the difference matters:

| File | Purpose | Do we look at its mistakes? |
|---|---|---|
| `my_testset.md` | **development set**: study its mistakes to decide what to fix | yes |
| `blind_testset.md` | **blind test set**: the headline number in the README | **no**, only the final scores, once |

As soon as you study a set's mistakes and change the data or code because of
them, that set stops being an independent measure. Keep the blind set blind:
write it, evaluate with `--errors 0`, and don't tune anything on it.

For the blind set, aim for **50–100 examples, half ordinary everyday messages**
(normal names in normal sentences) and half tricky ones.


The synthetic test set shows the model learned *our generator*. This set,
written by a person, shows whether it works on *real* text. Aim for
**200–300 examples**.

## Format

Write in `testset/my_testset.md`. One example per paragraph (blank line
between examples). Mark entities inline:

    Please send the cheque to [Ramya Krishnan](PERSON) at [Flat 12, Lotus Apartments, Anna Nagar, Chennai 600040](ADDRESS).

- `PERSON`: a person's name (full, first only, surname only, initials like `K. Ramesh`).
  Do **not** include titles: `Dr. [Anil Kumar](PERSON)`.
- `ADDRESS`: a postal address with street-level detail (house/flat/plot number,
  street, building, or locality + city/PIN). A city alone ("our Pune office")
  is **not** an address. Leave it unmarked.
- Company names are **not** people, even when they contain a name:
  `Dr. Reddy's Laboratories`, `Lakshmi Machine Works`, `Tata Motors`.
- Leave phone numbers, PAN, emails etc. unmarked; patterns handle those.
- Lines starting with `#` are comments.

## What makes a good test set

Variety matters more than volume. Mix:
- **Sources:** support chats, emails, delivery notes, loan/KYC forms, HR messages, clinic notes, WhatsApp-style messages
- **Styles:** formal, casual, all lower-case, ALL CAPS, typos
- **Code-mixed:** Hinglish, Tenglish, Tanglish ("Nenu Ravi, maa address...")
- **Names from everywhere:** North, South, East, West, Muslim, Christian, Sikh, Northeast
- **Hard negatives:** about 1 in 5 examples should contain *no* personal data but
  look like it could (company names, cities, product names, words like "Kiran" used as a word)
- **Real-world mess:** addresses split across lines, missing commas, landmarks ("near Apollo")

Write them yourself, the way people really type. Don't copy real customer
data; make it realistic but invented.

## Commands

    python ml/testset/label.py check  ml/testset/my_testset.md          # validate + stats
    python ml/testset/label.py export ml/testset/my_testset.md ml/testset/my_testset.jsonl
    python ml/evaluate.py --model ml/models/ner-v1 --data ml/testset/my_testset.jsonl

    # blind set: scores only, no error list
    python ml/testset/label.py export ml/testset/blind_testset.md ml/testset/blind_testset.jsonl
    python ml/evaluate.py --model ml/models/ner-v1 --data ml/testset/blind_testset.jsonl --errors 0


## The whole-system blind set (`blind_system.md`)

This one tests **everything at once**, the way a bank would see it: rules,
checksums and the ML model together, through the real gateway. Mark **every**
kind of personal data:

`PERSON` `ADDRESS` `AADHAAR` `PAN` `GSTIN` `UPI_ID` `IFSC` `PHONE` `EMAIL` `CARD` `PASSPORT` `VOTER_ID` `BANK_ACCOUNT`

See `examples_system.md` for the format.

**Rules for writing it**
- **Write it yourself, without AI.** About 100 messages: support chats, KYC
  notes, hospital front-desk notes, WhatsApp-style messages, emails, forms.
  Use English, Hinglish and other mixes, any style.
- **Use invented IDs with valid checksums:** run `bin/pahara fake-ids 30` and
  copy from it. An Aadhaar number typed by hand is valid only 1 time in 10, and
  the detector rightly ignores invalid ones. Phones, emails, UPI IDs and
  account numbers you can invent freely.
- **Write the IDs the way people really do:** with or without spaces, inside
  sentences, after "a/c", "PAN no.", "ph:", sometimes in lower case.
- **About 1 in 5 messages should have no personal data,** but look like they might
  (branch names, RBI circulars, product codes, order numbers).
- **Don't look at mistakes.** Run the scorer with the default `--errors 0`.

**Commands** (from the pahara folder)

    python ml/testset/label.py check  ml/testset/blind_system.md
    python ml/testset/label.py export ml/testset/blind_system.md ml/testset/blind_system.jsonl

    python ml/serve.py --mode balanced=ml/models/ner-v4-muril-real-onnx@0.4 \
        --mode high_recall=ml/models/ner-v4-muril-real-onnx,ml/models/ner-v3-muril-onnx@0.4
    bin/pahara serve -config eval/system.yaml          # second terminal

    python eval/system_eval.py ml/testset/blind_system.jsonl --key pk-dev-support   # balanced policy
    python eval/system_eval.py ml/testset/blind_system.jsonl --key pk-dev-risk      # strict, high recall

The headline number is **LEAKS**: how many marked values would have reached
the AI provider unchanged.
