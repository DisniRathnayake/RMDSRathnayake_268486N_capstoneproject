"""Self-consistency of the clothing gold set: batch 1 labels against the blind re-annotation (batch2_recheck.csv).

Reads data/annotation/gold_labels.jsonl (IDs and labels only) and data/annotation/batch2_recheck.csv
(has review text, git-ignored). Writes results/annotation_consistency.json with labels and counts only.

Reports at two levels:
  * span level      aspect strings compared exactly (what scripts/parse_annotations.py reports)
  * category level  both annotations mapped to the canonical categories and merged to one label per category
                    per review (the unit the model evaluation uses), plus Cohen's kappa for
                    (a) is the category mentioned at all (reviews x taxonomy categories)
                    (b) the sentiment, on categories both annotations mention

Run:  python -m src.annotation_agreement
"""
import csv
import json
from .canonical import Canonicaliser, review_categories
from .common import RESULTS, ROOT
from .metrics import evaluate

ANN = ROOT / "data" / "annotation"
POL = ("positive", "negative", "neutral")


def parse_cell(cell):
    out = []
    for part in (cell or "").split(";"):
        if "|" in part:
            asp, sent = part.rsplit("|", 1)
            if asp.strip() and sent.strip().lower() in POL:
                out.append({"aspect": asp.strip(), "sentiment": sent.strip().lower()})
    return out


def cohen_kappa(a, b, labels):
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return None if pe == 1 else (po - pe) / (1 - pe)


def main():
    gold = {}
    for line in open(ANN / "gold_labels.jsonl", encoding="utf-8"):
        d = json.loads(line)
        gold[d["review_id"]] = d["aspects"]
    rows = [r for r in csv.DictReader(open(ANN / "batch2_recheck.csv", encoding="utf-8")) if r["annotation"].strip()]
    ids = [r["review_id"] for r in rows if r["review_id"] in gold]
    re2 = {r["review_id"]: parse_cell(r["annotation"]) for r in rows}   # 'none' parses to []
    canon = Canonicaliser()
    cats = list(json.load(open(ROOT / "configs" / "canonical_aspects.json", encoding="utf-8"))["categories"])

    b1 = [gold[i] for i in ids]
    b2 = [re2[i] for i in ids]
    c1 = [review_categories(x, canon) for x in b1]
    c2 = [review_categories(x, canon) for x in b2]
    out = {"n_reviews": len(ids),
           "span_level": evaluate(b2, b1),
           "category_level": evaluate(c2, c1),
           "labels_batch1": sum(map(len, c1)), "labels_batch2": sum(map(len, c2)),
           "reviews_with_no_label": {"batch1": sum(not x for x in c1), "batch2": sum(not x for x in c2)}}

    pres1, pres2, s1, s2 = [], [], [], []
    for x, y in zip(c1, c2):
        dx, dy = {a["aspect"]: a["sentiment"] for a in x}, {a["aspect"]: a["sentiment"] for a in y}
        for c in cats:
            pres1.append(c in dx); pres2.append(c in dy)
        for c in dx.keys() & dy.keys():
            s1.append(dx[c]); s2.append(dy[c])
    k_pres, k_sent = cohen_kappa(pres1, pres2, [True, False]), cohen_kappa(s1, s2, POL)
    out["kappa_category_mentioned"] = {"kappa": None if k_pres is None else round(k_pres, 3), "cells": len(pres1),
                                       "taxonomy_categories": len(cats)}
    out["kappa_sentiment_on_shared_categories"] = {"kappa": None if k_sent is None else round(k_sent, 3), "n": len(s1),
                                                   "raw_agreement": round(sum(a == b for a, b in zip(s1, s2)) / max(len(s1), 1), 3)}
    (RESULTS / "annotation_consistency.json").write_text(json.dumps(out, indent=2))
    f = lambda e: f"P {e['precision']:.3f}  R {e['recall']:.3f}  F1 {e['f1']:.3f}"
    print(f"{len(ids)} reviews re-annotated; labels batch1 {out['labels_batch1']}, batch2 {out['labels_batch2']}")
    print("span level      aspect:", f(out["span_level"]["aspect_exact"]), "| pair:", f(out["span_level"]["pair_exact"]))
    print("category level  aspect:", f(out["category_level"]["aspect_exact"]), "| pair:", f(out["category_level"]["pair_exact"]))
    print("kappa category mentioned:", out["kappa_category_mentioned"])
    print("kappa sentiment (shared categories):", out["kappa_sentiment_on_shared_categories"])


if __name__ == "__main__":
    main()
