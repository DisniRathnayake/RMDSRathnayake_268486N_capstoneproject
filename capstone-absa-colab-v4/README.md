# Cross-Domain Aspect-Based Review Analysis with a Fine-Tuned Open-Source LLM

Capstone (CS5998), R.M.D.S. Rathnayake, 268486N.

Pipeline: review, extraction (baseline / prompted LLM / QLoRA fine-tuned LLM), aspect normalisation, sentiment, aggregation into a per-aspect report.
Only open-source models run locally in 4-bit; no external LLM APIs are used.

![Architecture](docs/architecture.png)

## Milestone 2 status

| Item | Status | Where |
|---|---|---|
| Data preprocessing | Done for both source domains and the clothing target | `src/prepare_data.py`, `src/prepare_clothing.py` |
| Exploratory data analysis | Done | `notebooks/01_eda.ipynb`, `results/eda/` |
| Baseline (spaCy + lexicon, spaCy + TF-IDF LR) | Done on source dev/test and clothing | `src/baseline_spacy.py`, `results/baseline_*.json` |
| Prompted LLM | Done: prompt v2 on source test and clothing; prompt v1 kept for comparison | `src/llm_prompted.py`, `src/schema.py`, `notebooks/colab_prompted_steps1_2.ipynb` |
| QLoRA fine-tuned LLM | Done: adapter `absa-qlora-v4` trained on the v4 data, evaluated on source dev/test and clothing | `src/build_sft_data.py`, `src/finetune_qlora.py` |
| Clothing evaluation and comparison | Done for all four methods | `src/eval_clothing.py`, `src/compare.py`, `results/comparison.md` |
| Aggregation and report view | Done for the prompted and fine-tuned extractors (first 300 clothing reviews) | `src/aggregate.py`, `app.py` (Streamlit) |
| System architecture diagram | Done | `docs/architecture.png` |
| Clothing gold set | 300 reviews annotated (60 per star rating). The 30-review blind recheck is annotated: category-level pair F1 between the two passes is 0.507, kappa 0.58 for "category mentioned" and 0.78 for sentiment (see "Annotation self-consistency") | `docs/ANNOTATION_GUIDELINES.md`, `data/annotation/gold_labels.jsonl` |
| Cross-domain aspect normalisation | Embedding layer and ablation done (CPU, from saved predictions). A SetFit sentiment head is not built | `src/embed_canonical.py`, `src/ablation_normalisation.py`, `results/normalisation_ablation.md` |
| Demo video (max 6 min) | Pending; script ready | `docs/DEMO_SCRIPT.md`, `src/demo.py` |

## Data

| Role | Dataset | Notes |
|---|---|---|
| Source (train/dev/test) | SemEval-2014 Task 4 laptops and restaurants, via ASTE-Data-V2 (Xu et al., EMNLP 2020) | Keeps the SemEval train/test split; dev is taken from train. Sentences are detokenised, duplicate (aspect, sentiment) entries are merged, and aspect-free sentences from the SemEval-2014 train XML make up about 20% of each split. Train / dev / test: 2,703 / 662 / 1,025 sentences. Counts: `results/source_preprocessing_stats.json`. |
| Target (evaluation only) | Amazon Reviews 2023, Clothing_Shoes_and_Jewelry (McAuley Lab) | 5,000 sampled reviews from 4,848 products, mean 58.6 words, 60.6% five-star and 5.2% one-star. Reviewer identifiers are dropped and the raw text is git-ignored. |
| Gold evaluation set | 300 clothing reviews annotated by the candidate | Only review IDs and labels are published. |

The category also covers shoes, jewelry, watches and bags, so the report describes the target domain as fashion and apparel products.

## Results

All LLM runs: `unsloth/Llama-3.2-3B-Instruct` in 4-bit on Google Colab, NVIDIA Tesla T4 (16 GB), with the Colab host CPU and RAM observed in a T4 session on 2026-12-17: 2 vCPUs (Intel Xeon @ 2.00 GHz, KVM virtual machine) and 12 GB RAM (about 11 GB available), no swap. Colab hardware can vary between sessions. The no-GPU steps (error analysis, significance, annotation agreement, normalisation ablation) ran on a 16-core, 31 GB Linux server. QLoRA ran for 3 epochs on the 2,703 training sentences. Seed 42 everywhere (`src/common.py`).
Package versions: `results/pip_freeze.txt` (torch 2.14.1, transformers 5.22.1, peft 0.21.2, bitsandbytes 0.50.2).

### Source domains (test set, 1,025 sentences)

| Method | Aspect F1 | Aspect F1 (relaxed) | Pair F1 | Pair F1 95% CI | Pair F1 (relaxed) | JSON validity | s/sentence |
|---|---|---|---|---|---|---|---|
| Baseline: spaCy + lexicon | 0.436 | 0.513 | 0.416 | 0.385 to 0.445 | 0.487 | n/a | n/a |
| Baseline: spaCy + TF-IDF LR | 0.436 | 0.513 | 0.384 | | 0.450 | n/a | n/a |
| Prompted LLM (prompt v2) | 0.627 | 0.701 | 0.566 | 0.540 to 0.592 | 0.632 | 0.977 | 3.01 |
| QLoRA fine-tuned LLM | 0.825 | 0.875 | 0.751 | 0.725 to 0.773 | 0.796 | 0.998 | 4.17 |

A pair is (aspect, sentiment). Relaxed matching is token-level: same tokens, one token sequence contained in the other, or token Jaccard >= 0.5.
Baseline pair F1 by domain: laptops 0.269, restaurants 0.486. Dev-set numbers are in `results/baseline_dev.json` and `results/finetuned_dev.json`.

### Clothing target (300 gold reviews)

| Method | Pair F1 (category) | Pair F1 95% CI | Aspect F1 (category) | Pair F1 (category, all reviews) | Net-sentiment corr. (Spearman) | Scored / gold reviews | JSON validity | s/review |
|---|---|---|---|---|---|---|---|---|
| Baseline: spaCy + lexicon | 0.176 | 0.143 to 0.204 | 0.204 | 0.176 | -0.043 | 300 / 300 | 1.000 | 0.02 |
| Baseline: spaCy + TF-IDF LR | 0.158 | 0.131 to 0.187 | 0.204 | 0.158 | -0.153 | 300 / 300 | 1.000 | 0.02 |
| Prompted LLM, prompt v1 (first run) | 0.291 | 0.258 to 0.321 | 0.365 | 0.278 | 0.718 | 225 / 300 | 0.926 | 16.10 |
| Prompted LLM, prompt v2 | 0.320 | 0.287 to 0.349 | 0.383 | 0.319 | 0.827 | 262 / 300 | 0.967 | 10.04 |
| QLoRA fine-tuned LLM | 0.394 | 0.362 to 0.426 | 0.445 | 0.391 | 0.600 | 297 / 300 | 0.998 | 11.83 |

### Cross-domain drop (pair F1, span level)

| Method | Source test | Clothing (literal gold) | Absolute drop | Relative drop |
|---|---|---|---|---|
| Baseline: spaCy + lexicon | 0.416 | 0.176 | 0.240 | 57.6% |
| Baseline: spaCy + TF-IDF LR | 0.384 | 0.160 | 0.224 | 58.3% |
| Prompted LLM (prompt v2) | 0.566 | 0.229 | 0.338 | 59.7% |
| QLoRA fine-tuned LLM | 0.751 | 0.355 | 0.396 | 52.8% |

Findings so far:
- The fine-tuned model is the best extractor on clothing (pair F1 0.394 against 0.320 prompted and 0.176 baseline) and has the smallest relative drop (52.8%, against 59.7% for the prompted model). Every method loses more than half of its source-domain F1.
- The prompted model tracks the per-category net sentiment best (Spearman 0.827, against 0.600 fine-tuned). 38 of the 300 gold reviews are excluded because at least one sentence gave invalid JSON after the retry, so compare it with the fine-tuned model on the all-reviews column (0.319 against 0.391).
- The baselines find few clothing aspects (about 1 per review) and do not agree with the gold net sentiment.

### Prompt comparison (prompted LLM)

Prompt v1 is the first prompt. Prompt v2 adds exact-copy rules, a limit on the reason length, source-domain examples written for this project, and a retry that tells the model why its first answer was rejected. The two were compared on 100 source-dev sentences and 100 unlabelled clothing sentences that are not in the gold set, so the clothing gold labels were not used to choose the prompt.

| Prompt | JSON validity (200 sentences) | Pair F1 on source dev sample | s/sentence |
|---|---|---|---|
| v1 | 0.895 | 0.479 | 3.44 |
| v2 | 0.970 | 0.469 | 2.83 |

The samples are small, so this shows the direction, not a precise gap. On the full clothing gold sentences v2 raised JSON validity from 0.926 to 0.967 and the scored reviews from 225 to 262.

### Failure modes (prompted LLM, prompt v2)

After the one retry, 41 of the 1,227 clothing gold sentences still failed (3.3%): 22 because the aspect was not an exact span of the sentence, 17 because the reason was not, and 2 because of malformed JSON. The retry recovered 17 more. On the source test set 24 of 1,025 sentences failed (11 aspect, 11 reason, 2 malformed). So the main failure is the model paraphrasing or rewording instead of copying exact words, not output cut off by the length limit. Under the protocol (one retry, then the sentence counts as a failure and the review is left out of the main score) this removes 38 reviews from the main score; the all-reviews column keeps them.

Generated table with every column: `results/comparison.md`. Per-method details: `results/clothing_<method>.json`.

### Error analysis (clothing, category level)

`python -m src.error_analysis` reads the saved predictions (no GPU, no review text) and writes `results/error_analysis.md` and `.json`. The 300 gold reviews hold 833 (category, sentiment) labels.

| Method | Correct | Wrong sentiment | Missed | Predicted | Spurious | Reviews with no prediction |
|---|---|---|---|---|---|---|
| Baseline: spaCy + lexicon | 100 | 16 (2%) | 717 (86%) | 306 | 190 (62%) | 34% |
| Prompted LLM, prompt v2 | 326 | 67 (8%) | 440 (53%) | 1,210 | 817 (68%) | 0% |
| QLoRA fine-tuned LLM | 299 | 40 (5%) | 494 (59%) | 697 | 358 (51%) | 8% |

- **Coverage, not polarity, is the main problem.** When a method finds a category it usually gets the sentiment right (2% to 8% wrong). It misses 53% to 86% of the gold labels. Many gold labels are implicit (only 52% of gold aspects occur in the text), so they cannot be found by an extractor that returns spans.
- **The baselines extract product nouns** (shoe, shirt, dress, bra) as aspects and find nothing in a third of the reviews.
- **The prompted model over-predicts**: about 4 labels per review against 2.8 gold, the most of any method. Its most frequent spurious labels are pronouns and generic words (it 44, generic 35, they 20, them 14). It finds more of the gold categories than the fine-tuned model (recall 0.44 against 0.18 on comfort, 0.27 against 0.09 on durability) but with lower precision.
- **The fine-tuned model is conservative**: higher precision, lower recall, and it is weakest on comfort and durability.
- **Reviews excluded for invalid output are longer, not different in sentiment.** The 38 excluded prompted reviews have 60.6 words on average (45.0 for the scored ones) and a similar rating (2.84 against 3.02). The exclusion therefore favours shorter reviews, not a sentiment group.
- **What-if: drop generic aspects.** Removing aspects that are generic words with no category lifts pair F1 for every method (baseline 0.176 to 0.183, prompted 0.320 to 0.357, fine-tuned 0.394 to 0.406) and does not change the ranking. It is not applied to the main table.

### Significance and sentiment accuracy

`python -m src.significance` (no GPU, no review text) writes `results/significance.md` and `.json`. It uses a paired bootstrap: the same reviews (or sentences) are resampled once and both methods are scored on the resample, 2,000 times, seed 42. "All 300" counts an invalid LLM output as no prediction; "valid for both" keeps only reviews where both methods produced valid JSON.

| Comparison (pair F1) | Unit | F1 first / second | Difference | 95% interval |
|---|---|---|---|---|
| Fine-tuned vs prompted, clothing (category), all 300 | 300 reviews | 0.392 / 0.300 | +0.092 | [+0.063, +0.123] |
| Fine-tuned vs prompted, clothing (category), valid for both | 261 reviews | 0.395 / 0.320 | +0.075 | [+0.045, +0.105] |
| Fine-tuned vs prompted, source test (span), all sentences | 1,025 sentences | 0.750 / 0.560 | +0.190 | [+0.163, +0.216] |
| Fine-tuned vs best baseline, clothing, all 300 | 300 reviews | 0.392 / 0.176 | +0.216 | [+0.181, +0.250] |
| Prompted vs best baseline, clothing, all 300 | 300 reviews | 0.300 / 0.176 | +0.124 | [+0.086, +0.159] |

Every interval excludes zero, so the ranking fine-tuned > prompted > baselines holds on both domains. The "all sentences" source figure for the prompted model (0.560) is slightly below the 0.566 in the main table because that table scores valid outputs only.

Sentiment accuracy on aspects that were found (matched one-to-one to a gold aspect; valid outputs only):

| Setting | Baseline | Baseline LR | Prompted | Fine-tuned |
|---|---|---|---|---|
| Clothing, category level | 0.862 (n=116) | 0.776 (n=116) | 0.835 (n=340) | 0.885 (n=338) |
| Source test, span level | n/a | n/a | 0.903 (n=846) | 0.910 (n=1,067) |

- When an aspect is found, the polarity is right 84% to 91% of the time for the LLMs. The prompted and fine-tuned intervals overlap on clothing ([0.793, 0.874] against [0.851, 0.918]), so polarity accuracy alone does not separate them.
- The fine-tuned model's lower net-sentiment correlation on clothing (0.600 against 0.827) therefore comes from coverage, not from wrong polarity: it reports far fewer comfort (12 against 66 gold), size (34 against 56) and fit (47 against 94) mentions than exist, so its per-category net scores rest on few and unrepresentative mentions.
- The matched counts are not comparable across methods as a quality measure: the prompted model predicts about 4 labels per review and the fine-tuned model about 2.4.

### Annotation self-consistency

`python -m src.annotation_agreement` compares the first-pass gold labels with a blind second pass of 30 reviews (`data/annotation/batch2_recheck.csv`, git-ignored because it holds review text) and writes `results/annotation_consistency.json` (labels and counts only). The second pass was done about three weeks after the first and was meant to be blind to it.

| Level | Aspect F1 | Pair F1 (aspect and sentiment) |
|---|---|---|
| Span (aspect strings compared exactly) | 0.517 | 0.476 |
| Category (canonical categories, as in the model evaluation) | 0.577 | 0.507 |

- Cohen's kappa: 0.58 for whether a category is mentioned in a review (30 reviews x 33 taxonomy categories), 0.78 for the sentiment on categories both passes labelled (n = 41, raw agreement 0.88).
- The first pass has 83 category labels on these reviews and the second 59, so the second pass is less exhaustive. Disagreement is mostly about which categories to label, not about polarity, which matches the model results above.
- Read the model scores against this ceiling: the best clothing pair F1 is 0.394 (fine-tuned), and the same annotator only reaches 0.507 against their own earlier labels. The sample is small (30 reviews), so these figures are indicative, not precise.

### Cross-domain layer: embedding-based aspect normalisation

The hand-written taxonomy (`configs/canonical_aspects.json`) lists aspect and opinion terms for each category. The embedding layer (`src/embed_canonical.py`) uses only the 33 category **names** as seeds: an extracted aspect goes to the seed with the highest cosine similarity (model `sentence-transformers/all-MiniLM-L6-v2`, 22M parameters, CPU) if the similarity reaches a threshold tau; for generic aspects such as "it" the opinion words are tried next. `python -m src.ablation_normalisation` re-scores the saved clothing predictions with four settings (no GPU, no review text in the output; the LLM predictions themselves are unchanged):

| Setting | What it does |
|---|---|
| none | the aspect keeps its own singularised phrase |
| hand | hand-written taxonomy (the main-table setting) |
| embed | similarity to the seed names only, no synonym lists |
| hybrid | hand taxonomy first, embeddings for what it leaves unmapped |

Pair F1 (category level, valid LLM outputs only). tau was chosen on 100 tuning reviews (embed 0.45, hybrid 0.55); the four columns are the other **200 held-out reviews**:

| Method | none | hand | embed | hybrid |
|---|---|---|---|---|
| Baseline: spaCy + lexicon | 0.089 | 0.168 | 0.172 | 0.191 |
| Baseline: spaCy + TF-IDF LR | 0.081 | 0.155 | 0.163 | 0.174 |
| Prompted LLM (v2) | 0.172 | 0.316 | 0.308 | 0.359 |
| QLoRA fine-tuned LLM | 0.251 | 0.405 | 0.361 | 0.434 |

Paired bootstrap on the held-out reviews (difference in pair F1, 95% interval):
- Normalisation matters most: embed against none is +0.136 [+0.098, +0.170] for the prompted model and +0.110 [+0.065, +0.151] for the fine-tuned model.
- Seed names alone are nearly as good as the hand lists for the prompted model (embed against hand -0.008 [-0.049, +0.030], not significant) and somewhat worse for the fine-tuned model (-0.044 [-0.084, -0.008]).
- The hybrid is best: +0.043 [+0.021, +0.066] (prompted) and +0.028 [+0.005, +0.051] (fine-tuned) over the hand taxonomy alone.

Effect on the cross-domain drop (informational; the source score is span level per sentence and the clothing score is category level per review, so the two are not like for like, and the "all 300" figures include the tuning half): fine-tuned 0.751 on source against 0.394 (hand) and 0.433 (hybrid) on clothing, a drop of 0.357 and 0.318; prompted 0.566 against 0.320 and 0.358, a drop of 0.246 and 0.208. The layer therefore narrows the gap by about 0.04, but this comes from a better mapping on the clothing side, not from a more robust extractor.

Caveats: the gold labels are mapped with the hand taxonomy, which favours the "hand" setting; the category inventory was written from the gold vocabulary; tau comes from a single 100-review split; and the SetFit sentiment head from the project definition is not built. It would address polarity, which is already right for 84% to 91% of found aspects (see "Significance and sentiment accuracy"), while the main loss is coverage.

## How clothing is evaluated

The clothing gold labels are mostly aspect categories (comfort, style, durability, ...) inferred from opinion words: only 52% of gold aspects occur in the review text (40% as whole words), while the extractors return literal spans. Both sides are mapped to canonical categories (`configs/canonical_aspects.json`, `src/canonical.py`) and merged to one label per category per review (dominant sentiment; a positive/negative tie becomes neutral). An extracted aspect is mapped by its aspect phrase first; if that is a generic or product word (dress, shoes, it), its opinion words are used instead (`comfortable` becomes `comfort`).

`src/eval_clothing.py` reports, per method:
1. Category-level aspect and pair F1 (primary), also over all reviews including those with invalid LLM output.
2. Span-level F1 against the part of the gold that literally occurs in the review. This is the only like-for-like comparison with the source-domain span F1, so the cross-domain drop is computed on it.
3. The correlation between system and gold net sentiment per category (categories with at least 10 gold mentions).

A review is excluded from the main metrics if any of its sentences produced invalid LLM output after one retry; the "all reviews" column keeps it.

The category inventory follows the gold vocabulary, and its surface-form lists were written after seeing the gold labels, so absolute category scores depend on the taxonomy. It is the same for every method, so the comparison between methods is fair. 83% of gold aspects hit a taxonomy term; the rest are part nouns (sleeve, strap, pocket) that keep their own name.

## Reproduce

```bash
pip install -r requirements.txt && python -m spacy download en_core_web_sm
python -m src.prepare_data && python -m src.build_sft_data            # data/processed/
python scripts/fetch_data.py amazon --n 5000 --out data/raw/amazon_clothing_sample.jsonl
python -m src.prepare_clothing                                         # data/processed/clothing_reviews.jsonl (git-ignored)
python -m src.baseline_spacy --split dev && python -m src.baseline_spacy --split test
python -m pytest -q tests

# GPU steps (reported runs used the model below on a T4)
MODEL=unsloth/Llama-3.2-3B-Instruct
python -m src.finetune_qlora --model $MODEL --out adapters/absa-qlora --epochs 3 --batch 4
python -m src.llm_prompted --split test --prompt v2 --model $MODEL                      # prompted
python -m src.llm_prompted --split test --model $MODEL --adapter adapters/absa-qlora    # fine-tuned
for m in baseline baseline_lr; do python -m src.eval_clothing --method $m; done
python -m src.eval_clothing --method prompted --prompt v2 --model $MODEL
python -m src.eval_clothing --method finetuned --model $MODEL --adapter adapters/absa-qlora
python -m src.compare                                                  # results/comparison.md
python -m src.error_analysis && python -m src.significance && python -m src.annotation_agreement && python -m src.ablation_normalisation   # no GPU (needs sentence-transformers): failure modes, paired bootstrap, annotation self-consistency
python -m src.aggregate --method finetuned --model $MODEL --adapter adapters/absa-qlora --limit 300
streamlit run app.py
```

`notebooks/colab_run.ipynb` runs the same steps on Colab. Step-by-step notes: `docs/RUNBOOK.md`.
The trained adapter (`absa-qlora-v4`, LoRA r=16, base `unsloth/Llama-3.2-3B-Instruct`) is not in git (too large). Download: [Hugging Face Hub](https://huggingface.co/DisniR/absa-qlora-v4) (`adapter_model.safetensors`, 37 MB, public), or the [Google Drive folder](https://drive.google.com/drive/folders/1tb6md7bdTv9Tvjy5XE4eAn1ccsekxI8o?usp=drive_link). The Drive folder also holds `checkpoint-*` subfolders; they are training snapshots and are not needed. Load it with `PeftModel.from_pretrained(base_model, "DisniR/absa-qlora-v4")` or pass the downloaded folder as `--adapter`.

## Limitations

- The reported LLM runs use the 3B model, the smaller-GPU fallback allowed by the proposal, not Llama-3-8B.
- The prompted LLM was run on the source test set but not on the full source dev set (a 100-sentence dev sample was used to compare prompts). Prompt v1 has no source test run, so only prompt v2 has a cross-domain drop.
- Clothing scoring is per review (merged by category) while source scoring is per sentence, so the drop compares two different units.
- Single annotator for the clothing gold set. The blind recheck of 30 reviews agrees with the first pass at category-level pair F1 0.507 (below), so the gold is noisy and model scores near that level cannot be separated from annotation noise. Implicit aspects and sarcasm are out of scope.
- The baseline only emits a noun attached to an opinion word, so product nouns such as "dress" can appear as aspects; the gold guidelines exclude product names.
- ASTE drops sentences with no aspect-opinion pair and the "conflict" label. The added aspect-free sentences all come from the SemEval-2014 train XML, so the test portion of them is not from the official test set.
- Clothing_Shoes_and_Jewelry is broader than garments; frequent nouns such as shoe, sock and earring show this in the EDA.
- The Amazon sample is drawn from the first 400,000 lines of the category file, so it may not be a uniformly random sample.

## Compliance

robots.txt and terms are checked before any scraping. Reviewer identifiers are dropped. Raw review text is not committed (`.gitignore`); only scripts, review IDs and labels are.
