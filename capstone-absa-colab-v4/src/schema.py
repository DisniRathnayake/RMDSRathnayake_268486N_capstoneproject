"""Output schema, prompt and validator shared by the prompted and fine-tuned LLM extractors."""
import json, re
from .common import SENTIMENTS

SYSTEM = ("You extract product aspects from a review. Return ONLY a JSON list. Each item has "
          '"aspect" (a phrase copied from the review), "sentiment" (positive, negative or neutral) '
          'and "reason" (the opinion words copied from the review). Return [] if there is no aspect.')

FEW_SHOT = [
    ("The battery life is great but the screen is too dim.",
     [{"aspect": "battery life", "sentiment": "positive", "reason": "great"},
      {"aspect": "screen", "sentiment": "negative", "reason": "too dim"}]),
    ("Service was slow and the staff were rude.",
     [{"aspect": "Service", "sentiment": "negative", "reason": "slow"},
      {"aspect": "staff", "sentiment": "negative", "reason": "rude"}]),
    ("I bought this last week.", []),
]


# Prompt v2 (prompted extractor only; fine-tuning and the first prompted run use v1 above).
# Stricter copy rules, a length limit on the reason, and examples written for this project (source-domain style,
# no target-domain text). Used together with a repair retry that tells the model why attempt 1 was rejected.
SYSTEM_V2 = ("You extract product aspects and their sentiment from ONE sentence of a review. Return ONLY a JSON list, "
             "nothing else. Each item has \"aspect\" (the exact words from the sentence that name the thing being judged, "
             "usually 1 to 3 words), \"sentiment\" (positive, negative or neutral) and \"reason\" (the exact opinion words "
             "from the sentence, at most 5 words). Copy aspect and reason character for character from the sentence: never "
             "paraphrase and never add words that are not in the sentence. Do not use generic words such as it, this, "
             "product or item as an aspect. Return at most 5 items. Return [] if the sentence has no aspect with an opinion.")

FEW_SHOT_V2 = FEW_SHOT[:3] + [
    ("It's a nice laptop, but the keyboard feels cheap.",
     [{"aspect": "keyboard", "sentiment": "negative", "reason": "feels cheap"}]),
    ("The delivery took 30 minutes.",
     [{"aspect": "delivery", "sentiment": "neutral", "reason": "took 30 minutes"}]),
]

PROMPT_VERSIONS = ("v1", "v2")


def build_prompt(review: str, few_shot=True, version="v1", feedback=None) -> str:
    """version "v1" is the original prompt (also used for fine-tuning). feedback (v2 retry) is the validator message."""
    v2 = version == "v2"
    parts = [SYSTEM_V2 if v2 else SYSTEM, ""]
    if few_shot:
        for r, out in (FEW_SHOT_V2 if v2 else FEW_SHOT):
            parts += [f"Review: {r}", f"Output: {json.dumps(out)}", ""]
    parts += [f"Review: {review}"]
    if feedback:
        parts += [f"Note: your previous answer was rejected ({feedback}). Copy every aspect and reason exactly as "
                  "written in the review and keep each reason short."]
    parts += ["Output:"]
    return "\n".join(parts)


def parse_output(raw: str):
    """Extract the first JSON list in the text. Returns the list or None."""
    dec = json.JSONDecoder()
    for m in re.finditer(r"\[", raw):               # first '[' that starts a parseable JSON list
        try:
            data, _ = dec.raw_decode(raw[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(data, list):
            return data
    return None


def validate(items, review: str):
    """Schema + span check. Returns (ok, error)."""
    if items is None:
        return False, "not a JSON list"
    low = review.lower()
    for it in items:
        if not isinstance(it, dict) or not {"aspect", "sentiment", "reason"} <= set(it):
            return False, "missing keys"
        if it["sentiment"] not in SENTIMENTS:
            return False, "bad sentiment"
        if not isinstance(it["aspect"], str) or it["aspect"].lower() not in low:
            return False, "aspect not a span of the review: %r" % it["aspect"]
        if not isinstance(it["reason"], str) or it["reason"].lower() not in low:
            return False, "reason not a span of the review: %r" % it["reason"]
    return True, ""
