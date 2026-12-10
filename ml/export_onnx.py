"""Export a trained detector to ONNX, optionally with 8-bit weights.

ONNX Runtime runs transformer models on a plain CPU faster than PyTorch, and
dynamic int8 quantisation shrinks the weights about 4x and speeds up the
matrix multiplications further. Use this for servers without a GPU.

    python ml/export_onnx.py --model ml/models/ner-v3-muril --out ml/models/ner-v3-muril-onnx --int8

The output folder holds model.onnx (fp32), model.int8.onnx (if --int8), the
tokenizer and the metadata; serve.py / evaluate.py load it automatically.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import torch


class Wrapper(torch.nn.Module):
    """Fixed positional signature for export: (input_ids, attention_mask[, token_type_ids])."""

    def __init__(self, model, with_types):
        super().__init__()
        self.model, self.with_types = model, with_types

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kw = {"input_ids": input_ids, "attention_mask": attention_mask}
        if self.with_types:
            kw["token_type_ids"] = token_type_ids
        return self.model(**kw).logits


GATE_SENTENCES = [
    {"text": "Deliver to Ramya Krishnan at Flat 12, Lotus Apartments, Anna Nagar, Chennai 600040.", "spans": []},
    {"text": "Hi, I am Sravani Kondapalli. Send the documents to H.No. 3-45, Gandhi Nagar, Kakinada.", "spans": []},
    {"text": "Customer Mohammed Irfan from Lucknow called about his EMI.", "spans": []},
    {"text": "Dr. Reddy's Laboratories reported strong results this quarter.", "spans": []},
    {"text": "bhai rohit ka parcel b-204 shanti kunj sector 21 noida pe bhej do", "spans": []},
]


def int8_gate(path, check_data, max_drop):
    """Accept int8 only if it matches fp32 closely: overlap F1 of int8 measured
    against the fp32 model's own predictions (and against gold labels if dev
    data is given) must stay within max_drop."""
    from onnx_detector import OnnxDetector
    from spans import score

    rows = [json.loads(l) for l in open(check_data)] if check_data else GATE_SENTENCES
    fp, q = OnnxDetector(path, prefer_int8=False), OnnxDetector(path, prefer_int8=True, force=True)
    fp_pred = [fp.detect(r["text"]) for r in rows]
    q_pred = [q.detect(r["text"]) for r in rows]
    agree = score([[s[:3] for s in p] for p in fp_pred], q_pred)["overlap"]["ALL"][2]
    report = f"agreement with fp32 (overlap F1) {agree:.3f}"
    if check_data:
        # With labelled dev data, judge on what matters: F1 and (for privacy) recall must not drop.
        rf = score([r["spans"] for r in rows], fp_pred)["overlap"]["ALL"]
        rq = score([r["spans"] for r in rows], q_pred)["overlap"]["ALL"]
        report += f"; dev F1 fp32 {rf[2]:.3f} vs int8 {rq[2]:.3f}, recall {rf[1]:.3f} vs {rq[1]:.3f}"
        ok = (rf[2] - rq[2]) <= max_drop and (rf[1] - rq[1]) <= max_drop
    else:
        ok = agree >= 0.95  # no labels: int8 must reproduce fp32's detections closely
    return ok, report


def main():
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--int8", action="store_true", help="also write a dynamically quantised int8 model")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--int8-only", action="store_true", help="skip the fp32 export if model.onnx already exists")
    ap.add_argument("--check-data", default=None, help="JSONL (dev data) for the int8 accuracy gate")
    ap.add_argument("--max-f1-drop", type=float, default=0.02, help="int8 is accepted only if overlap F1 drops less than this")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForTokenClassification.from_pretrained(a.model).eval()
    enc = tok("Deliver to Ramya Krishnan at Flat 12, Lotus Apartments, Chennai", return_tensors="pt")
    with_types = "token_type_ids" in enc
    names = ["input_ids", "attention_mask"] + (["token_type_ids"] if with_types else [])
    args = tuple(enc[n] for n in names)
    os.makedirs(a.out, exist_ok=True)
    fp32 = os.path.join(a.out, "model.onnx")
    if not (a.int8_only and os.path.exists(fp32)):
        dyn = {n: {0: "batch", 1: "seq"} for n in names}
        dyn["logits"] = {0: "batch", 1: "seq"}
        torch.onnx.export(Wrapper(model, with_types), args, fp32, input_names=names, output_names=["logits"],
                          dynamic_axes=dyn, opset_version=a.opset, dynamo=False)
        model.eval()  # the legacy exporter leaves the model in training mode (dropout on)
        print(f"wrote {fp32} ({os.path.getsize(fp32) / 2**20:.0f} MB)")

    tok.save_pretrained(a.out)
    model.config.save_pretrained(a.out)
    meta_src = os.path.join(a.model, "pahara.json")
    meta = json.load(open(meta_src)) if os.path.exists(meta_src) else {}
    meta.update({"onnx_from": a.model, "int8_ok": False})
    json.dump(meta, open(os.path.join(a.out, "pahara.json"), "w"), indent=2)

    if a.int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        q = os.path.join(a.out, "model.int8.onnx")
        # Only the matrix multiplications, one scale per output channel. Quantising the
        # embedding table (Gather) with one scale for the whole table destroyed MuRIL's
        # 197K-row embeddings: recall fell from 92% to 7%.
        quantize_dynamic(fp32, q, weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul"])
        print(f"wrote {q} ({os.path.getsize(q) / 2**20:.0f} MB)")
        ok, report = int8_gate(a.out, a.check_data, a.max_f1_drop)
        meta["int8_ok"] = ok
        meta["int8_check"] = report
        json.dump(meta, open(os.path.join(a.out, "pahara.json"), "w"), indent=2)
        print(("int8 ACCEPTED: " if ok else "int8 REJECTED (fp32 will be used): ") + report)

    # sanity check: ONNX logits match PyTorch
    import numpy as np
    import onnxruntime as ort

    with torch.no_grad():
        want = Wrapper(model.eval(), with_types)(*args).numpy()
    sess = ort.InferenceSession(fp32, providers=["CPUExecutionProvider"])
    # unused inputs (e.g. token_type_ids for DistilBERT) are pruned from the graph
    got = sess.run(["logits"], {i.name: enc[i.name].numpy() for i in sess.get_inputs()})[0]
    print(f"max |onnx fp32 - torch| logit difference: {np.abs(got - want).max():.2e}")


if __name__ == "__main__":
    main()
