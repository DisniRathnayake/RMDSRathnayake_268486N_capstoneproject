"""Few-shot prompted open-source LLM extractor (local, 4-bit). No external APIs.

`extract_with_retry` works with any generate(prompt)->str function, so the same code evaluates the
prompted model and the QLoRA fine-tuned model (pass fine_tuned=True and the adapter path).
Invalid output gets one retry, then is logged as a failure and excluded from that method's score.

Run (GPU):  python -m src.llm_prompted --split dev --model meta-llama/Meta-Llama-3-8B-Instruct
"""
import argparse, hashlib, json, os, random, time
from collections import Counter
from .common import PROCESSED, RESULTS, SEED, read_jsonl, set_seed
from .schema import PROMPT_VERSIONS, build_prompt, parse_output, validate
from .metrics import evaluate, bootstrap_ci


PROMPT_MAX_TOKENS = {"v1": 200, "v2": 256}      # v2 allows a little more room so long sentences are not cut off


def _gen(generate, prompt, sample):
    if not sample:
        return generate(prompt)
    try:
        return generate(prompt, sample=True)     # retry with light sampling: greedy would repeat the same failure
    except TypeError:
        return generate(prompt)                  # mock generators without the kwarg


def failure_kind(raw, err):
    """Short failure category for the error analysis (keeps raw text out of the logs)."""
    if err == "not a JSON list":
        body = raw.split("[", 1)[1] if "[" in raw else None
        if body is None:
            return "no JSON list in output"
        return "truncated or malformed JSON" if "]" not in body else "malformed JSON"
    return err.split(":")[0]


def extract_with_retry(review, generate, few_shot=True, version="v1"):
    """First try + one retry. With prompt v2 the retry also tells the model why the first answer was rejected."""
    raw, err, kinds = "", "", []
    for attempt in range(2):
        feedback = err if (attempt > 0 and version != "v1") else None
        raw = _gen(generate, build_prompt(review, few_shot, version, feedback), sample=attempt > 0)
        items = parse_output(raw)
        ok, err = validate(items, review)
        if ok:
            return {"ok": True, "items": items, "raw": raw, "attempts": attempt + 1, "first_try_kind": kinds[0] if kinds else ""}
        kinds.append(failure_kind(raw, err))
    return {"ok": False, "items": [], "raw": raw, "attempts": 2, "error": err, "kind": kinds[-1], "first_try_kind": kinds[0]}


class ResultCache:
    """Append-only JSONL cache so an interrupted run (for example a Colab disconnect) resumes where it stopped.
    Keys are hashes; the values hold model outputs, so keep the file private (it is not part of the repo)."""

    def __init__(self, path=None, salt=""):
        self.path, self.salt, self.d = path, salt, {}
        if path and os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:          # last line cut off by a disconnect
                    continue
                self.d[rec["k"]] = rec["v"]

    def key(self, text, few_shot, version):
        return hashlib.sha1(f"{self.salt}|{version}|{int(few_shot)}|{text}".encode("utf-8")).hexdigest()

    def put(self, k, v):
        self.d[k] = v
        if self.path:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"k": k, "v": v}) + "\n")


def extract_cached(review, generate, few_shot=True, version="v1", cache=None):
    """extract_with_retry plus timing ("t" seconds) and the optional resume cache."""
    k = cache.key(review, few_shot, version) if cache is not None else None
    if k is not None and k in cache.d:
        return cache.d[k]
    t0 = time.time()
    r = extract_with_retry(review, generate, few_shot, version)
    r["t"] = time.time() - t0
    if cache is not None:
        cache.put(k, r)
    return r


def hf_generator(model_name, adapter=None, max_new_tokens=200):
    """Local 4-bit generator via transformers + bitsandbytes (lazy imports, needs a GPU)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(model_name)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16 if (torch.cuda.get_device_capability()[0] >= 8) else torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb, device_map="auto")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    def generate(prompt, sample=False):
        ids = tok(prompt, return_tensors="pt").to(model.device)
        kw = dict(do_sample=True, temperature=0.3, top_p=0.9) if sample else dict(do_sample=False)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new_tokens, pad_token_id=tok.eos_token_id,
                                 stop_strings=["\nReview:", "\n\n"], tokenizer=tok, **kw)
        text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        return text.split("\nReview:")[0]          # drop any continued few-shot blocks
    return generate


def run(rows, generate, few_shot=True, version="v1", cache=None, progress=50):
    results, t0 = [], time.time()
    for i, r in enumerate(rows):
        results.append(extract_cached(r["text"], generate, few_shot, version, cache))
        if progress and (i + 1) % progress == 0:
            print(f"  {i + 1}/{len(rows)} sentences, {time.time() - t0:.0f}s elapsed", flush=True)
    secs = sum(x.get("t", 0.0) for x in results) / max(len(rows), 1)     # model time only, also correct after a resume
    return results, secs


def score(rows, results, seconds_per_review, name):
    valid = [(r, x) for r, x in zip(rows, results) if x["ok"]]
    preds = [x["items"] for _, x in valid]
    golds = [r["aspects"] for r, _ in valid]
    out = {"method": name, "n": len(rows), "json_validity_rate": len(valid) / max(len(rows), 1),
           "seconds_per_review": seconds_per_review, "metrics": evaluate(preds, golds),
           # strict: every sentence counts, an invalid output is an empty prediction (no survivorship bias)
           "metrics_strict_all": evaluate([x["items"] for x in results], [r["aspects"] for r in rows]),
           "metrics_scope_note": "metrics = valid outputs only; metrics_strict_all = all sentences",
           # why sentences failed after the retry, and what the first attempt failed on (retry recovery)
           "failure_breakdown": dict(Counter(x["kind"] for x in results if not x["ok"])),
           "first_try_failure_breakdown": dict(Counter(x["first_try_kind"] for x in results if x["first_try_kind"])),
           "retry_recovered": sum(1 for x in results if x["ok"] and x["attempts"] == 2)}
    if preds:
        out["pair_exact_f1_ci"] = bootstrap_ci(preds, golds, n_boot=300)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--model", default="meta-llama/Meta-Llama-3-8B-Instruct")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (fine-tuned run)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sample", type=int, default=None, help="random subset of this many sentences (seed 42)")
    ap.add_argument("--prompt", default="v1", choices=PROMPT_VERSIONS, help="prompted run only; the fine-tuned run always uses v1")
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. _ab_v2")
    ap.add_argument("--cache", default=None, help="JSONL file that lets an interrupted run resume (keep it private)")
    args = ap.parse_args()
    set_seed()
    rows = read_jsonl(PROCESSED / f"{args.split}.jsonl")
    if args.sample:
        rows = random.Random(SEED).sample(rows, min(args.sample, len(rows)))
    rows = rows[: args.limit]
    version = "v1" if args.adapter else args.prompt
    gen = hf_generator(args.model, args.adapter, max_new_tokens=PROMPT_MAX_TOKENS[version])
    name = "finetuned" if args.adapter else "prompted"
    cache = ResultCache(args.cache, salt=f"{args.model}|{args.adapter}") if args.cache else None
    results, secs = run(rows, gen, few_shot=not args.adapter, version=version, cache=cache)
    out = score(rows, results, secs, name)
    out["prompt_version"] = version
    RESULTS.mkdir(exist_ok=True)
    from .common import write_jsonl
    write_jsonl([{"id": r["id"], "text": r["text"], "gold": r["aspects"], "ok": x["ok"], "items": x["items"],
                  "raw": x["raw"], "error": x.get("error", "")} for r, x in zip(rows, results)],
                RESULTS / f"preds_{name}_{args.split}{args.tag}.jsonl")
    (RESULTS / f"{name}_{args.split}{args.tag}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "metrics"}, indent=2))
    print(json.dumps(out["metrics"]["pair_exact"], indent=2))
