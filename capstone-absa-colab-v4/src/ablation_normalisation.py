"""Ablation of the cross-domain aspect-normalisation layer on the clothing gold set (Step 5, part 1).

Reads the saved clothing predictions (raw extracted aspects, no GPU for the LLMs) and re-scores them at category level
with four ways of turning an extracted aspect into a canonical category:

  none     the aspect keeps its own singularised phrase (no normalisation)
  hand     hand-written taxonomy, configs/canonical_aspects.json (the main-table setting)
  embed    sentence-embedding similarity to the category SEED NAMES only (src/embed_canonical.py), no synonym lists
  hybrid   hand taxonomy first, embedding layer for the items the taxonomy leaves unmapped

The gold side is the same in every variant (gold_categories in the prediction files).
tau (one cosine threshold, shared by all methods) is chosen on a 100-review tuning half of the 300 gold reviews and
the variants are compared on the other 200 reviews ("held-out"). Scores on all 300 are shown too; they include the
tuning half and are therefore optimistic for embed and hybrid. Reviews with invalid LLM output are left out, as in the
main table.

Run:  python -m src.ablation_normalisation [--model sentence-transformers/all-MiniLM-L6-v2]
Writes results/normalisation_ablation.json and .md (category names, counts and scores only; no review text).
"""
import argparse
import json
import random
from collections import Counter
from statistics import mean
from .canonical import CONFIG, Canonicaliser, review_categories, tokens
from .common import RESULTS, read_jsonl
from .embed_canonical import DEFAULT_MODEL, EmbeddingCanonicaliser, HybridCanonicaliser, NoNormaliser, st_encoder
from .metrics import evaluate
from . import significance as sig
from .significance import paired_bootstrap

METHODS = ["baseline", "baseline_lr", "prompted", "finetuned"]
TAU_GRID = [round(0.30 + 0.05 * i, 2) for i in range(11)]            # 0.30 ... 0.80


def load(method):
    return {r["review_id"]: r for r in read_jsonl(RESULTS / f"preds_clothing_{method}.jsonl")}


def split_ids(ids, n_tune=100, seed=42):
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    return set(ids[:n_tune]), set(ids[n_tune:])


def score(rows, canon, ids, key="pair_exact"):
    """F1 (and P, R) of the rows (valid outputs only) in `ids` when predictions are mapped with `canon`."""
    rows = [r for r in rows.values() if r["ok"] and r["review_id"] in ids]
    pred = [review_categories(r["pred"], canon) for r in rows]
    gold = [r["gold_categories"] for r in rows]
    return evaluate(pred, gold)[key], len(rows), pred, gold


def source_f1(method, key="pair_exact"):
    """In-domain (source test) span F1, same lookup as eval_clothing.source_f1 (not imported: it pulls in spaCy)."""
    try:
        if method in ("baseline", "baseline_lr"):
            d = json.load(open(RESULTS / "baseline_test.json"))
            return d["spacy_lexicon" if method == "baseline" else "spacy_tfidf_lr"]["all"][key]["f1"]
        return json.load(open(RESULTS / f"{method}_test.json"))["metrics"][key]["f1"]
    except FileNotFoundError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()

    hand = Canonicaliser()
    seeds = list(json.load(open(CONFIG, encoding="utf-8"))["categories"])
    preds = {m: load(m) for m in METHODS}
    ids = sorted(preds["finetuned"])
    tune, held = split_ids(ids)

    emb = EmbeddingCanonicaliser(st_encoder(a.model), seeds, tau=0.5, hand=hand)
    texts = set()
    for rows in preds.values():
        for r in rows.values():
            for it in r["pred"]:
                texts.add(emb.phrase(it["aspect"]))
                texts.add(" ".join(tokens(it.get("reason", ""))))
    emb.warm(texts)
    hyb = HybridCanonicaliser(hand, emb)
    none = NoNormaliser(hand)

    class Tau:                                                         # adapter: same object, different threshold
        def __init__(self, base, tau):
            self.base, self.tau = base, tau

        def explain(self, aspect, reason=""):
            if isinstance(self.base, HybridCanonicaliser):
                cat, route = self.base.hand.explain(aspect, reason)
                if route in ("fallback", "generic_unmapped"):
                    e, er = self.base.emb.explain(aspect, reason, tau=self.tau)
                    if er != "unmapped":
                        return e, er
                return cat, route
            return self.base.explain(aspect, reason, tau=self.tau)

    # tau chosen on the tuning half by the mean pair F1 of the two LLM extractors
    sweep = {}
    for name, base in (("embed", emb), ("hybrid", hyb)):
        sweep[name] = {str(t): round(mean(score(preds[m], Tau(base, t), tune)[0]["f1"] for m in ("prompted", "finetuned")), 4) for t in TAU_GRID}
    best = {n: max(TAU_GRID, key=lambda t: (sweep[n][str(t)], -t)) for n in sweep}

    variants = {"none": none, "hand": hand, "embed": Tau(emb, best["embed"]), "hybrid": Tau(hyb, best["hybrid"])}
    out = {"model": a.model, "seeds": seeds, "tau_grid": TAU_GRID, "tau_chosen_on_tuning_half": best,
           "tuning_sweep_mean_f1_llm": sweep, "tuning_reviews": len(tune), "held_out_reviews": len(held), "scores": {}, "significance_heldout": {}}
    for m in METHODS:
        out["scores"][m] = {}
        for v, canon in variants.items():
            ho, n_ho, _, _ = score(preds[m], canon, held)
            al, n_al, _, _ = score(preds[m], canon, set(ids))
            asp, _, _, _ = score(preds[m], canon, held, key="aspect_exact")
            out["scores"][m][v] = {"held_out_pair_f1": round(ho["f1"], 3), "held_out_precision": round(ho["precision"], 3),
                                   "held_out_recall": round(ho["recall"], 3), "held_out_aspect_f1": round(asp["f1"], 3),
                                   "held_out_scored_reviews": n_ho, "all_pair_f1": round(al["f1"], 3), "all_scored_reviews": n_al}
        out["scores"][m]["source_test_pair_f1_span"] = source_f1(m)
    # route usage of the embedding layer
    routes = {}
    for m in METHODS:
        c = Counter(variants["embed"].explain(it["aspect"], it.get("reason", ""))[1] for r in preds[m].values() if r["ok"] for it in r["pred"])
        routes[m] = dict(c)
    out["embed_routes"] = routes

    # paired bootstrap on the held-out reviews, reviews valid in both settings (same reviews, so valid-only is shared)
    sig.N_BOOT = a.boot
    for m in ("prompted", "finetuned"):
        for v, ref in (("embed", "hand"), ("hybrid", "hand"), ("embed", "none")):
            _, _, pa, gold = score(preds[m], variants[v], held)
            _, _, pb, gold_b = score(preds[m], variants[ref], held)
            assert gold == gold_b
            out["significance_heldout"][f"{m}: {v} vs {ref}"] = paired_bootstrap(pa, pb, gold)
    (RESULTS / "normalisation_ablation.json").write_text(json.dumps(out, indent=2))

    L = [f"Embedding model: `{a.model}`. Seeds: the {len(seeds)} category names only. tau chosen on {len(tune)} tuning reviews: "
         f"embed {best['embed']}, hybrid {best['hybrid']}. Pair F1 (category), valid LLM outputs only.", "",
         f"| Method | none | hand taxonomy | embed | hybrid | (all 300: none / hand / embed / hybrid) |", "|---|---|---|---|---|---|"]
    for m in METHODS:
        s = out["scores"][m]
        L.append(f"| {m} | {s['none']['held_out_pair_f1']} | {s['hand']['held_out_pair_f1']} | {s['embed']['held_out_pair_f1']} | {s['hybrid']['held_out_pair_f1']} | "
                 + " / ".join(str(s[v]["all_pair_f1"]) for v in variants) + " |")
    L += ["", f"First four columns: {len(held)} held-out reviews (not used to choose tau). Last column: all reviews, includes the tuning half.", "",
          "Paired bootstrap of the pair-F1 difference on the held-out reviews (positive = first setting better):", "",
          "| Comparison | F1 first / second | Difference | 95% interval |", "|---|---|---|---|"]
    for k, r in out["significance_heldout"].items():
        L.append(f"| {k} | {r['f1_a']} / {r['f1_b']} | {r['diff']:+} | [{r['ci95'][0]:+}, {r['ci95'][1]:+}] |")
    L += ["", "Route used by the embed variant (all valid predictions):", "", "| Method | aspect similarity | reason similarity | unmapped |", "|---|---|---|---|"]
    for m, c in routes.items():
        L.append(f"| {m} | {c.get('embed_aspect', 0)} | {c.get('embed_reason', 0)} | {c.get('unmapped', 0)} |")
    (RESULTS / "normalisation_ablation.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
