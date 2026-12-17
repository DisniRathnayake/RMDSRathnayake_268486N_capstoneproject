"""Embedding-based normalisation, tested with a fake encoder (no model download)."""
import numpy as np
from src.canonical import Canonicaliser, review_categories
from src.embed_canonical import EmbeddingCanonicaliser, HybridCanonicaliser, NoNormaliser

SEEDS = ["comfort", "fit", "price"]
CONCEPT = {"comfort": 0, "comfortable": 0, "cozy": 0, "fit": 1, "fits": 1, "price": 2, "cost": 2}


def encode(texts):
    out = []
    for t in texts:
        v = np.zeros(4)
        hit = [CONCEPT[w] for w in t.split() if w in CONCEPT]
        if hit:
            v[hit[0]] = 1.0
        else:
            v[3] = 1.0                      # unknown words share one direction, orthogonal to every seed
        out.append(v)
    return np.array(out)


def make(tau=0.5):
    return EmbeddingCanonicaliser(encode, SEEDS, tau=tau, hand=Canonicaliser())


def test_aspect_maps_to_nearest_seed_above_threshold():
    assert make().explain("cost") == ("price", "embed_aspect")


def test_generic_aspect_falls_back_to_reason():
    assert make().explain("it", "so comfortable") == ("comfort", "embed_reason")


def test_below_threshold_stays_unmapped_with_own_phrase():
    cat, route = make().explain("straps", "love")
    assert route == "unmapped" and cat == "strap"


def test_works_with_review_categories_and_merges_per_category():
    items = [{"aspect": "cost", "sentiment": "negative", "reason": "high"},
             {"aspect": "price", "sentiment": "negative", "reason": "too much"}]
    assert review_categories(items, make()) == [{"aspect": "price", "sentiment": "negative"}]


def test_no_normaliser_keeps_singular_phrase():
    assert NoNormaliser().explain("The Straps")[0] == "strap"


def test_hybrid_uses_hand_taxonomy_first_and_embedding_only_for_unmapped():
    hand = Canonicaliser()
    hyb = HybridCanonicaliser(hand, make())
    assert hyb.explain("fit")[1] == "aspect_term"                 # hand taxonomy answers
    assert hyb.explain("xyzzy", "cozy") == ("comfort", "embed_reason")   # hand taxonomy leaves it unmapped
