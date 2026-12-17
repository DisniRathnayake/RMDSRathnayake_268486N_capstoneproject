"""Paired significance tests and sentiment-only accuracy, from the saved prediction files (no GPU, no review text in the output).

1. Paired bootstrap of the pair-F1 difference between two methods on the SAME reviews/sentences
   (resample the units once, score both methods on the resample; report the 95% interval of the difference
   and the share of resamples where the first method is better).
2. Sentiment accuracy given the aspect was found: of the predicted aspects that match a gold aspect, how many
   carry the right polarity. This separates "finds the aspect" from "gets the polarity right".

Run:  python -m src.significance      # writes results/significance.json and results/significance.md
"""
import json
import random
from .common import RESULTS, read_jsonl
from .metrics import evaluate, exact_match

PAIRS_CLOTHING = [("finetuned", "prompted"), ("finetuned", "baseline"), ("prompted", "baseline"), ("finetuned", "baseline_lr")]
N_BOOT, SEED = 2000, 42


def f1(preds, golds):
    return evaluate(preds, golds)["pair_exact"]["f1"]


def paired_bootstrap(pa, pb, golds):
    rng = random.Random(SEED)
    n = len(golds)
    diffs = []
    for _ in range(N_BOOT):
        idx = [rng.randrange(n) for _ in range(n)]
        g = [golds[i] for i in idx]
        diffs.append(f1([pa[i] for i in idx], g) - f1([pb[i] for i in idx], g))
    diffs.sort()
    point = f1(pa, golds) - f1(pb, golds)
    return {"f1_a": round(f1(pa, golds), 3), "f1_b": round(f1(pb, golds), 3), "diff": round(point, 3),
            "ci95": [round(diffs[int(.025 * N_BOOT)], 3), round(diffs[int(.975 * N_BOOT) - 1], 3)],
            "share_a_better": round(sum(d > 0 for d in diffs) / N_BOOT, 3), "units": n}


def sentiment_given_found(preds, golds, match):
    """Greedy one-to-one aspect matching (as in metrics), then polarity accuracy on matched pairs.
    Returns accuracy, matched count, bootstrap 95% CI over units."""
    per_unit = []
    for p, g in zip(preds, golds):
        used, ok, tot = set(), 0, 0
        for x in p:
            for j, y in enumerate(g):
                if j not in used and match(x["aspect"], y["aspect"]):
                    used.add(j); tot += 1; ok += x["sentiment"] == y["sentiment"]
                    break
        per_unit.append((ok, tot))
    acc = lambda u: sum(a for a, _ in u) / max(sum(t for _, t in u), 1)
    rng = random.Random(SEED)
    vals = sorted(acc([per_unit[rng.randrange(len(per_unit))] for _ in per_unit]) for _ in range(1000))
    return {"accuracy": round(acc(per_unit), 3), "matched": sum(t for _, t in per_unit),
            "ci95": [round(vals[25], 3), round(vals[974], 3)]}


def clothing_rows(method):
    return {r["review_id"]: r for r in read_jsonl(RESULTS / f"preds_clothing_{method}.jsonl")}


def source_rows(method):
    return {r["id"]: r for r in read_jsonl(RESULTS / f"preds_{method}_test.jsonl")}


def main():
    cl = {m: clothing_rows(m) for m in ("baseline", "baseline_lr", "prompted", "finetuned")}
    ids = sorted(cl["finetuned"])
    out = {"n_boot": N_BOOT, "seed": SEED, "clothing_category": {}, "source_test_span": {}, "sentiment_given_found": {}}

    for a, b in PAIRS_CLOTHING:
        gold = [cl[a][i]["gold_categories"] for i in ids]
        both = [i for i in ids if cl[a][i]["ok"] and cl[b][i]["ok"]]
        # strict: a review with invalid LLM output counts as "no prediction"
        strict = lambda m: [cl[m][i]["pred_categories"] if cl[m][i]["ok"] else [] for i in ids]
        out["clothing_category"][f"{a} vs {b}"] = {
            "strict_all_300": paired_bootstrap(strict(a), strict(b), gold),
            "both_valid": paired_bootstrap([cl[a][i]["pred_categories"] for i in both], [cl[b][i]["pred_categories"] for i in both],
                                           [cl[a][i]["gold_categories"] for i in both])}

    src = {m: source_rows(m) for m in ("prompted", "finetuned")}
    sids = sorted(src["finetuned"])
    sgold = [src["finetuned"][i]["gold"] for i in sids]
    sp = lambda m: [src[m][i]["items"] if src[m][i]["ok"] else [] for i in sids]
    out["source_test_span"]["finetuned vs prompted (strict, all sentences)"] = paired_bootstrap(sp("finetuned"), sp("prompted"), sgold)

    for m in ("baseline", "baseline_lr", "prompted", "finetuned"):
        ok = [i for i in ids if cl[m][i]["ok"]]
        out["sentiment_given_found"][f"clothing_category/{m}"] = sentiment_given_found(
            [cl[m][i]["pred_categories"] for i in ok], [cl[m][i]["gold_categories"] for i in ok], lambda x, y: x == y)
    for m in ("prompted", "finetuned"):
        ok = [i for i in sids if src[m][i]["ok"]]
        out["sentiment_given_found"][f"source_test_span/{m}"] = sentiment_given_found(
            [src[m][i]["items"] for i in ok], [src[m][i]["gold"] for i in ok], exact_match)

    (RESULTS / "significance.json").write_text(json.dumps(out, indent=2))
    L = [f"Paired bootstrap of the pair-F1 difference ({N_BOOT} resamples, seed {SEED}). Positive = first method better.", "",
         "| Comparison | Level | Reviews / sentences | F1 first | F1 second | Difference | 95% interval | First better in |", "|---|---|---|---|---|---|---|---|"]
    for name, d in out["clothing_category"].items():
        for k, label in (("strict_all_300", "clothing, category, all 300 (invalid output = no prediction)"), ("both_valid", "clothing, category, reviews valid for both")):
            r = d[k]
            L.append(f"| {name} | {label} | {r['units']} | {r['f1_a']} | {r['f1_b']} | {r['diff']:+} | [{r['ci95'][0]:+}, {r['ci95'][1]:+}] | {r['share_a_better']:.1%} |")
    for name, r in out["source_test_span"].items():
        L.append(f"| {name} | source test, span | {r['units']} | {r['f1_a']} | {r['f1_b']} | {r['diff']:+} | [{r['ci95'][0]:+}, {r['ci95'][1]:+}] | {r['share_a_better']:.1%} |")
    L += ["", "Sentiment accuracy on aspects that were found (matched to a gold aspect), valid outputs only:", "",
          "| Setting | Method | Matched aspects | Sentiment accuracy | 95% CI |", "|---|---|---|---|---|"]
    for k, r in out["sentiment_given_found"].items():
        s, m = k.split("/")
        L.append(f"| {s} | {m} | {r['matched']} | {r['accuracy']:.3f} | [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] |")
    (RESULTS / "significance.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
