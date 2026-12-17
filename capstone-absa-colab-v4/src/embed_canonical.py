"""Embedding-based aspect normalisation (cross-domain layer, Step 5).

Instead of the hand-written term lists in configs/canonical_aspects.json, an extracted aspect is mapped to a
canonical category by sentence-embedding similarity to the SEED NAMES of the categories only (fit, size,
comfort, ...). No synonym lists are used.

Mapping of an extracted item (aspect, reason):
  1. cosine(aspect phrase, seed names) >= tau   -> best seed         (route "embed_aspect")
  2. otherwise cosine(reason, seed names) >= tau -> best seed         (route "embed_reason")
     (an aspect such as "it" or "product" carries no category; its opinion words, e.g. "comfortable", do)
  3. otherwise the item keeps its own singularised phrase             (route "unmapped")

`EmbeddingCanonicaliser` has the same `explain(aspect, reason)` interface as `canonical.Canonicaliser`, so it can be
passed to `canonical.review_categories` unchanged. The encoder is injected (`encode(list[str]) -> 2-D array of
L2-normalised vectors`), so tests run without downloading a model. Vectors are cached per distinct string.

`HybridCanonicaliser` uses the hand taxonomy first and the embedding layer only for items the taxonomy leaves unmapped.
"""
import numpy as np
from .canonical import Canonicaliser, tokens

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def st_encoder(model_name=DEFAULT_MODEL):
    """Real encoder (needs sentence-transformers; downloads the public model on first use)."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, device="cpu")
    return lambda texts: np.asarray(model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False))


class EmbeddingCanonicaliser:
    def __init__(self, encode, seeds, tau=0.5, hand=None):
        self.encode, self.tau = encode, tau
        self.seeds = list(seeds)
        self.seed_vecs = np.asarray(encode(self.seeds))
        self.hand = hand or Canonicaliser()          # only used for its tokeniser and determiner list
        self._cache = {}

    def _vec(self, text):
        if text not in self._cache:
            self._cache[text] = np.asarray(self.encode([text]))[0]
        return self._cache[text]

    def warm(self, texts):
        """Encode many strings in one batch."""
        new = sorted({t for t in texts if t and t not in self._cache})
        if new:
            for t, v in zip(new, np.asarray(self.encode(new))):
                self._cache[t] = v

    def phrase(self, aspect):
        return " ".join(t for t in tokens(aspect) if t not in self.hand.det)

    def best(self, text):
        """(best seed, cosine) for a text; (None, -1) for empty text."""
        if not text:
            return None, -1.0
        sims = self.seed_vecs @ self._vec(text)
        i = int(np.argmax(sims))
        return self.seeds[i], float(sims[i])

    def explain(self, aspect, reason="", tau=None):
        tau = self.tau if tau is None else tau
        ph = self.phrase(aspect)
        cat, s = self.best(ph)
        if cat is not None and s >= tau:
            return cat, "embed_aspect"
        rs = " ".join(tokens(reason))
        cat, s = self.best(rs)
        if cat is not None and s >= tau:
            return cat, "embed_reason"
        return ph or "generic", "unmapped"

    def category(self, aspect, reason=""):
        return self.explain(aspect, reason)[0]


class HybridCanonicaliser:
    """Hand taxonomy first; the embedding layer only for what the taxonomy leaves unmapped."""

    def __init__(self, hand, emb):
        self.hand, self.emb = hand, emb

    def explain(self, aspect, reason=""):
        cat, route = self.hand.explain(aspect, reason)
        if route in ("fallback", "generic_unmapped"):
            e_cat, e_route = self.emb.explain(aspect, reason)
            if e_route != "unmapped":
                return e_cat, e_route
        return cat, route


class NoNormaliser:
    """Ablation 'without the layer': the aspect keeps its own singularised phrase."""

    def __init__(self, hand=None):
        self.hand = hand or Canonicaliser()

    def explain(self, aspect, reason=""):
        ph = " ".join(t for t in tokens(aspect) if t not in self.hand.det)
        return ph or "generic", "none"
