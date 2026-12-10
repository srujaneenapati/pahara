"""Fine-tune a small transformer to tag PERSON and ADDRESS spans.

    python ml/datagen.py --out ml/data
    python ml/train.py --data ml/data --out ml/models/ner-v1            # Mac GPU / NVIDIA / CPU, auto-detected
    python ml/train.py --data ml/data --out ml/models/ner-v1 --max-train 3000 --epochs 1   # quick check

Base model: distilbert-base-multilingual-cased (6 layers, cased, multilingual
vocabulary so Devanagari/Telugu script can be added later).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch

from model import Detector, best_device
from spans import LABEL2ID, LABELS, bio_labels, format_scores, score


def load(path, limit=None):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return rows[:limit] if limit else rows


def encode(rows, tok, max_len):
    feats = []
    for r in rows:
        enc = tok(r["text"], return_offsets_mapping=True, truncation=True, max_length=max_len)
        enc["labels"] = bio_labels(enc.pop("offset_mapping"), r["spans"], r["text"])
        feats.append(enc)
    return feats


def collate(batch, pad_id):
    T = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), T), pad_id)
    att = torch.zeros((len(batch), T), dtype=torch.long)
    lab = torch.full((len(batch), T), -100)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"])
        att[i, :n] = 1
        lab[i, :n] = torch.tensor(b["labels"])
    return {"input_ids": ids, "attention_mask": att, "labels": lab}


def evaluate(det: Detector, rows):
    preds = [det.detect(r["text"]) for r in rows]
    return score([r["spans"] for r in rows], preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="ml/data")
    ap.add_argument("--out", default="ml/models/ner-v1")
    ap.add_argument("--base", default="distilbert-base-multilingual-cased")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--extra", nargs="*", default=[], help="extra training JSONL files (e.g. LLM-written data)")
    ap.add_argument("--extra-repeat", type=int, default=2, help="how many times to include each extra file")
    ap.add_argument("--dev-file", default=None, help="choose the best epoch on this file instead of synthetic dev")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--freeze-embeddings", action="store_true",
                    help="don't train the word-embedding table (saves ~2 GB for big-vocabulary models like MuRIL/XLM-R)")
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps (effective batch = batch x accum)")
    a = ap.parse_args()

    from transformers import AutoModelForTokenClassification, AutoTokenizer

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    device = best_device() if a.device == "auto" else a.device
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForTokenClassification.from_pretrained(
        a.base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID).to(device)
    if a.freeze_embeddings:
        frozen = 0
        for name, p in model.named_parameters():
            if "word_embeddings" in name:
                p.requires_grad_(False)
                frozen += p.numel()
        print(f"froze {frozen / 1e6:.0f}M embedding parameters")
    train_rows = load(os.path.join(a.data, "train.jsonl"), a.max_train)
    for path in a.extra:
        if os.path.exists(path):
            extra = load(path)
            train_rows += extra * a.extra_repeat
            print(f"added {len(extra)} examples x{a.extra_repeat} from {path}")
    dev_rows = load(a.dev_file) if a.dev_file else load(os.path.join(a.data, "dev.jsonl"))
    feats = encode(train_rows, tok, a.max_len)
    steps = math.ceil(len(feats) / (a.batch * a.accum)) * a.epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / (steps - warm))))
    print(f"device {device} | {len(feats)} train / {len(dev_rows)} dev examples | {steps} steps | base {a.base}")

    os.makedirs(a.out, exist_ok=True)
    best_f1, step = -1.0, 0
    for epoch in range(a.epochs):
        model.train()
        random.shuffle(feats)
        t0 = time.time()
        micro = 0
        for i in range(0, len(feats), a.batch):
            batch = {k: v.to(device) for k, v in collate(feats[i:i + a.batch], tok.pad_token_id).items()}
            loss = model(**batch).loss / a.accum
            loss.backward()
            micro += 1
            if micro % a.accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}/{steps} loss {loss.item() * a.accum:.4f} "
                      f"({(time.time() - t0) / step if epoch == 0 else (time.time() - t0) / (micro // a.accum):.2f}s/step)", flush=True)
        model.eval()
        model.save_pretrained(a.out + "/_last")
        tok.save_pretrained(a.out + "/_last")
        det = Detector(a.out + "/_last", device=device)
        res = evaluate(det, dev_rows)
        f1 = res["overlap"]["ALL"][2]
        print(format_scores(res, f"dev after epoch {epoch}"), flush=True)
        if f1 > best_f1:
            best_f1 = f1
            model.save_pretrained(a.out)
            tok.save_pretrained(a.out)
            json.dump({"base": a.base, "labels": LABELS, "epoch": epoch, "dev_overlap_f1": f1,
                       "train_examples": len(feats)}, open(os.path.join(a.out, "pahara.json"), "w"), indent=2)
    test_path = os.path.join(a.data, "test.jsonl")
    if os.path.exists(test_path):
        res = evaluate(Detector(a.out, device=device), load(test_path))
        print(format_scores(res, "synthetic test (names never seen in training)"))
        json.dump(res, open(os.path.join(a.out, "test_scores.json"), "w"), indent=2)
    print(f"saved best model (dev overlap F1 {best_f1:.3f}) to {a.out}")


if __name__ == "__main__":
    main()
