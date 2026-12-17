| Method | Gold labels | Correct | Wrong sentiment | Missed | Predicted | Spurious | Reviews with no prediction |
|---|---|---|---|---|---|---|---|
| baseline | 833 | 100 | 16 (2%) | 717 (86%) | 306 | 190 (62%) | 34% |
| baseline_lr | 833 | 90 | 26 (3%) | 717 (86%) | 306 | 190 (62%) | 34% |
| prompted | 833 | 326 | 67 (8%) | 440 (53%) | 1210 | 817 (68%) | 0% |
| finetuned | 833 | 299 | 40 (5%) | 494 (59%) | 697 | 358 (51%) | 8% |

Recall per gold category (share of gold labels whose category was found, any sentiment):

| Category | Gold | baseline | baseline_lr | prompted | finetuned |
|---|---|---|---|---|---|
| fit | 94 | 0.11 | 0.11 | 0.52 | 0.43 |
| style | 94 | 0.16 | 0.16 | 0.41 | 0.29 |
| material | 76 | 0.18 | 0.18 | 0.62 | 0.67 |
| comfort | 66 | 0.09 | 0.09 | 0.44 | 0.18 |
| quality | 57 | 0.30 | 0.30 | 0.47 | 0.42 |
| size | 56 | 0.07 | 0.07 | 0.43 | 0.36 |
| price | 30 | 0.17 | 0.17 | 0.57 | 0.73 |
| color | 30 | 0.40 | 0.40 | 0.77 | 0.77 |
| durability | 22 | 0.00 | 0.00 | 0.27 | 0.09 |
| stretch | 17 | 0.12 | 0.12 | 0.76 | 0.53 |
| length | 15 | 0.20 | 0.20 | 0.40 | 0.40 |

Most frequent spurious categories (predicted, not in the gold):

- baseline: shoe (7), shirt (6), dress (5), way (4), bra (4), foot (4)
- baseline_lr: shoe (7), shirt (6), dress (5), way (4), bra (4), foot (4)
- prompted: it (44), generic (35), they (20), fit (18), size (16), them (14)
- finetuned: size (14), material (13), shirt (8), dress (7), fit (7), care (6)

What-if: drop aspects that are generic words with no category (it, they, product, ...). Pair F1 (category), scored reviews only:

| Method | Precision | Recall | F1 | F1 with generic aspects dropped (precision) |
|---|---|---|---|---|
| baseline | 0.327 | 0.120 | 0.176 | 0.183 (0.386) |
| baseline_lr | 0.294 | 0.108 | 0.158 | 0.165 (0.347) |
| prompted | 0.267 | 0.399 | 0.320 | 0.357 (0.323) |
| finetuned | 0.431 | 0.362 | 0.394 | 0.406 (0.462) |

Reviews left out of the main score because of invalid LLM output, against the scored reviews:

| Method | Group | Reviews | Mean words | Mean longest sentence (words) | Mean rating | Share 1 to 2 stars |
|---|---|---|---|---|---|---|
| prompted | excluded | 38 | 60.6 | 21.5 | 2.84 | 42% |
| prompted | scored | 262 | 45.0 | 18.6 | 3.02 | 40% |
| finetuned | excluded | 3 | 31.7 | 14.3 | 3.0 | 33% |
| finetuned | scored | 297 | 47.2 | 19.1 | 3.0 | 40% |
