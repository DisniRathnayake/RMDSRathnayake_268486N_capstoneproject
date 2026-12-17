"""Prompted extractor logic, tested with mock generators (no GPU)."""
import json
from src.llm_prompted import extract_with_retry, failure_kind, score
from src.schema import build_prompt, validate, parse_output, FEW_SHOT_V2

REVIEW = "The screen is too dim."
GOOD = json.dumps([{"aspect": "screen", "sentiment": "negative", "reason": "too dim"}])
BAD = json.dumps([{"aspect": "display", "sentiment": "negative", "reason": "too dim"}])   # aspect not in the sentence


def test_v1_prompt_unchanged_for_finetuning():
    p = build_prompt(REVIEW, few_shot=False)
    assert p.endswith(f"Review: {REVIEW}\nOutput:") and "Note:" not in p and "exact words" not in p


def test_v2_fewshot_examples_pass_the_validator():
    for text, out in FEW_SHOT_V2:
        assert validate(parse_output(json.dumps(out)), text)[0], text


def test_v2_retry_includes_validator_feedback_v1_does_not():
    seen = []

    def make(version_calls):
        def gen(prompt, sample=False):
            version_calls.append(prompt)
            return BAD if len(version_calls) == 1 else GOOD
        return gen
    r2 = extract_with_retry(REVIEW, make(seen), version="v2")
    assert r2["ok"] and r2["attempts"] == 2 and r2["first_try_kind"] == "aspect not a span of the review"
    assert "Note: your previous answer was rejected" in seen[1] and "'display'" in seen[1] and "Note:" not in seen[0]
    seen1 = []
    r1 = extract_with_retry(REVIEW, make(seen1), version="v1")
    assert r1["ok"] and "Note:" not in seen1[1]


def test_failure_after_retry_is_logged_with_kind():
    r = extract_with_retry(REVIEW, lambda p, sample=False: BAD, version="v2")
    assert not r["ok"] and r["items"] == [] and r["kind"] == "aspect not a span of the review"


def test_failure_kinds():
    assert failure_kind("no list here", "not a JSON list") == "no JSON list in output"
    assert failure_kind('[{"aspect": "screen", "sentiment": "neg', "not a JSON list") == "truncated or malformed JSON"
    assert failure_kind('[{"a": }]', "not a JSON list") == "malformed JSON"
    assert failure_kind("", "bad sentiment") == "bad sentiment"


def test_score_reports_failure_breakdown():
    rows = [{"text": REVIEW, "aspects": [{"aspect": "screen", "sentiment": "negative", "reason": "dim"}]}] * 3
    res = [extract_with_retry(REVIEW, g, version="v2") for g in
           (lambda p, sample=False: GOOD, lambda p, sample=False: BAD, lambda p, sample=False: "oops")]
    out = score(rows, res, 0.1, "prompted")
    assert out["json_validity_rate"] == 1 / 3
    assert out["failure_breakdown"] == {"aspect not a span of the review": 1, "no JSON list in output": 1}


def test_resume_cache_skips_finished_sentences(tmp_path):
    from src.llm_prompted import ResultCache, run
    path = str(tmp_path / "c.jsonl")
    calls = []

    def gen(prompt, sample=False):
        calls.append(1)
        return GOOD
    rows = [{"text": REVIEW}, {"text": "The screen is too dim, really."}]
    run(rows, gen, version="v2", cache=ResultCache(path, "m"), progress=0)
    n = len(calls)
    with open(path, "a") as f:
        f.write('{"k": "cut off')                       # a line truncated by a disconnect must not break the resume
    results, secs = run(rows, gen, version="v2", cache=ResultCache(path, "m"), progress=0)
    assert len(calls) == n and all(r["ok"] for r in results) and secs >= 0
    assert ResultCache(path, "other-model").key(REVIEW, True, "v2") != ResultCache(path, "m").key(REVIEW, True, "v2")
