"""Error analysis of the extractors on the clothing gold set (category level), from the saved prediction files.

No GPU and no review text in the output: only category names, counts and review IDs.
For each method it splits every gold and predicted (category, sentiment) label into
  * correct            category found with the right sentiment
  * wrong sentiment    category found, sentiment differs
  * missed             gold category not predicted
  * spurious           predicted category not in the gold
and reports per-category recall, the most frequent spurious categories, the share of reviews with no
prediction, and how the reviews that an LLM run left out (invalid JSON) differ from the scored ones.

Run:  python -m src.error_analysis        # writes results/error_analysis.json and results/error_analysis.md
"""
import json
from collections import Counter
from statistics import mean
from .canonical import Canonicaliser, review_categories
from .common import PROCESSED, RESULTS, read_jsonl
from .metrics import evaluate

METHODS = ["baseline", "baseline_lr", "prompted", "finetuned"]


def load(method):
    return {r["review_id"]: r for r in read_jsonl(RESULTS / f"preds_clothing_{method}.jsonl")}


def analyse(preds):
    c, per_cat, spurious, empty, n_pred = Counter(), {}, Counter(), 0, 0
    for r in preds.values():
        gold = {a["aspect"]: a["sentiment"] for a in r["gold_categories"]}
        pred = {a["aspect"]: a["sentiment"] for a in r["pred_categories"]}
        n_pred += len(pred)
        empty += not pred
        for cat, s in gold.items():
            d = per_cat.setdefault(cat, Counter())
            d["gold"] += 1
            if cat not in pred:
                c["missed"] += 1
            elif pred[cat] == s:
                c["correct"] += 1
                d["found"] += 1; d["right_sentiment"] += 1
            else:
                c["wrong_sentiment"] += 1
                d["found"] += 1
        for cat in pred:
            if cat not in gold:
                c["spurious"] += 1
                spurious[cat] += 1
    n_gold = sum(d["gold"] for d in per_cat.values())
    return {
        "reviews": len(preds), "gold_labels": n_gold, "predicted_labels": n_pred,
        "correct": c["correct"], "wrong_sentiment": c["wrong_sentiment"], "missed": c["missed"], "spurious": c["spurious"],
        "share_gold_missed": round(c["missed"] / max(n_gold, 1), 3),
        "share_gold_found_with_wrong_sentiment": round(c["wrong_sentiment"] / max(n_gold, 1), 3),
        "share_predictions_spurious": round(c["spurious"] / max(n_pred, 1), 3),
        "reviews_with_no_prediction": round(empty / max(len(preds), 1), 3),
        "per_category": {k: {"gold": d["gold"], "recall": round(d["found"] / d["gold"], 2),
                             "sentiment_right_when_found": round(d["right_sentiment"] / d["found"], 2) if d["found"] else None}
                         for k, d in sorted(per_cat.items(), key=lambda kv: -kv[1]["gold"])},
        "top_spurious": spurious.most_common(8),
    }


def excluded_vs_scored(preds, reviews):
    """How the reviews left out of the main score (invalid LLM output) differ from the scored ones."""
    out = {}
    for name, flag in (("excluded", False), ("scored", True)):
        ids = [i for i, r in preds.items() if r["ok"] == flag]
        rows = [reviews[i] for i in ids]
        if not rows:
            continue
        out[name] = {"reviews": len(rows),
                     "mean_words": round(mean(len(r["text"].split()) for r in rows), 1),
                     "mean_sentences": round(mean(len(r["sentences"]) for r in rows), 2),
                     "mean_longest_sentence_words": round(mean(max(len(s.split()) for s in r["sentences"]) for r in rows), 1),
                     "mean_rating": round(mean(r["rating"] for r in rows), 2),
                     "share_1_2_star": round(sum(r["rating"] <= 2 for r in rows) / len(rows), 2)}
    return out


def generic_filter_whatif(preds, canon):
    """What if aspects that map to no category and are generic words (it, they, product, ...) were dropped?
    Same scored reviews as the main table; the primary metric is unchanged, this is an analysis only."""
    rows = [r for r in preds.values() if r["ok"]]
    gold = [r["gold_categories"] for r in rows]
    out = {}
    for name, drop in (("default", False), ("generic_dropped", True)):
        e = evaluate([review_categories(r["pred"], canon, drop_unmapped_generic=drop) for r in rows], gold)["pair_exact"]
        out[name] = {k: round(e[k], 3) for k in ("precision", "recall", "f1")}
    return out


def main():
    canon = Canonicaliser()
    reviews = {r["review_id"]: r for r in read_jsonl(PROCESSED / "clothing_reviews.jsonl")}
    result = {m: analyse(load(m)) for m in METHODS}
    result["generic_filter_whatif"] = {m: generic_filter_whatif(load(m), canon) for m in METHODS}
    result["llm_excluded_vs_scored"] = {m: excluded_vs_scored(load(m), reviews) for m in ("prompted", "finetuned")}
    (RESULTS / "error_analysis.json").write_text(json.dumps(result, indent=2))

    L = ["| Method | Gold labels | Correct | Wrong sentiment | Missed | Predicted | Spurious | Reviews with no prediction |", "|---|---|---|---|---|---|---|---|"]
    for m in METHODS:
        a = result[m]
        L.append(f"| {m} | {a['gold_labels']} | {a['correct']} | {a['wrong_sentiment']} ({a['share_gold_found_with_wrong_sentiment']:.0%}) | "
                 f"{a['missed']} ({a['share_gold_missed']:.0%}) | {a['predicted_labels']} | {a['spurious']} ({a['share_predictions_spurious']:.0%}) | "
                 f"{a['reviews_with_no_prediction']:.0%} |")
    L += ["", "Recall per gold category (share of gold labels whose category was found, any sentiment):", "",
          "| Category | Gold | " + " | ".join(METHODS) + " |", "|---|---|" + "---|" * len(METHODS)]
    for cat, d in result["finetuned"]["per_category"].items():
        if d["gold"] < 15:
            continue
        L.append(f"| {cat} | {d['gold']} | " + " | ".join(f"{result[m]['per_category'].get(cat, {}).get('recall', 0):.2f}" for m in METHODS) + " |")
    L += ["", "Most frequent spurious categories (predicted, not in the gold):", ""]
    for m in METHODS:
        L.append(f"- {m}: " + ", ".join(f"{k} ({n})" for k, n in result[m]["top_spurious"][:6]))
    L += ["", "What-if: drop aspects that are generic words with no category (it, they, product, ...). Pair F1 (category), scored reviews only:", "",
          "| Method | Precision | Recall | F1 | F1 with generic aspects dropped (precision) |", "|---|---|---|---|---|"]
    for m in METHODS:
        w = result["generic_filter_whatif"][m]
        L.append(f"| {m} | {w['default']['precision']:.3f} | {w['default']['recall']:.3f} | {w['default']['f1']:.3f} | "
                 f"{w['generic_dropped']['f1']:.3f} ({w['generic_dropped']['precision']:.3f}) |")
    L += ["", "Reviews left out of the main score because of invalid LLM output, against the scored reviews:", "",
          "| Method | Group | Reviews | Mean words | Mean longest sentence (words) | Mean rating | Share 1 to 2 stars |", "|---|---|---|---|---|---|---|"]
    for m, g in result["llm_excluded_vs_scored"].items():
        for name, d in g.items():
            L.append(f"| {m} | {name} | {d['reviews']} | {d['mean_words']} | {d['mean_longest_sentence_words']} | {d['mean_rating']} | {d['share_1_2_star']:.0%} |")
    (RESULTS / "error_analysis.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
