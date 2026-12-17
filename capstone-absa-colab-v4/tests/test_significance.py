"""Paired bootstrap and sentiment-given-found helpers (no GPU, no data files)."""
from src.metrics import exact_match
from src.significance import paired_bootstrap, sentiment_given_found

A = lambda a, s: {"aspect": a, "sentiment": s}


def test_sentiment_given_found_counts_only_matched_aspects():
    preds = [[A("fit", "positive"), A("price", "negative")], [A("color", "negative")]]
    golds = [[A("fit", "positive"), A("size", "negative")], [A("color", "positive")]]
    r = sentiment_given_found(preds, golds, exact_match)
    assert r["matched"] == 2 and r["accuracy"] == 0.5


def test_paired_bootstrap_perfect_vs_empty():
    golds = [[A("fit", "positive")] for _ in range(30)]
    r = paired_bootstrap([list(g) for g in golds], [[] for _ in golds], golds)
    assert r["f1_a"] == 1.0 and r["f1_b"] == 0.0 and r["share_a_better"] == 1.0 and r["ci95"][0] > 0


def test_paired_bootstrap_identical_methods_has_zero_difference():
    golds = [[A("fit", "positive")], [A("size", "negative")]] * 15
    r = paired_bootstrap(golds, golds, golds)
    assert r["diff"] == 0 and r["ci95"] == [0, 0] and r["share_a_better"] == 0
