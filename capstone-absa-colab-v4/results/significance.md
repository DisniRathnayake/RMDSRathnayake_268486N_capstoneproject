Paired bootstrap of the pair-F1 difference (2000 resamples, seed 42). Positive = first method better.

| Comparison | Level | Reviews / sentences | F1 first | F1 second | Difference | 95% interval | First better in |
|---|---|---|---|---|---|---|---|
| finetuned vs prompted | clothing, category, all 300 (invalid output = no prediction) | 300 | 0.392 | 0.3 | +0.092 | [+0.063, +0.123] | 100.0% |
| finetuned vs prompted | clothing, category, reviews valid for both | 261 | 0.395 | 0.32 | +0.075 | [+0.045, +0.105] | 100.0% |
| finetuned vs baseline | clothing, category, all 300 (invalid output = no prediction) | 300 | 0.392 | 0.176 | +0.216 | [+0.181, +0.25] | 100.0% |
| finetuned vs baseline | clothing, category, reviews valid for both | 297 | 0.394 | 0.177 | +0.216 | [+0.181, +0.251] | 100.0% |
| prompted vs baseline | clothing, category, all 300 (invalid output = no prediction) | 300 | 0.3 | 0.176 | +0.124 | [+0.086, +0.159] | 100.0% |
| prompted vs baseline | clothing, category, reviews valid for both | 262 | 0.32 | 0.186 | +0.134 | [+0.096, +0.172] | 100.0% |
| finetuned vs baseline_lr | clothing, category, all 300 (invalid output = no prediction) | 300 | 0.392 | 0.158 | +0.234 | [+0.2, +0.268] | 100.0% |
| finetuned vs baseline_lr | clothing, category, reviews valid for both | 297 | 0.394 | 0.16 | +0.234 | [+0.201, +0.268] | 100.0% |
| finetuned vs prompted (strict, all sentences) | source test, span | 1025 | 0.75 | 0.56 | +0.19 | [+0.163, +0.216] | 100.0% |

Sentiment accuracy on aspects that were found (matched to a gold aspect), valid outputs only:

| Setting | Method | Matched aspects | Sentiment accuracy | 95% CI |
|---|---|---|---|---|
| clothing_category | baseline | 116 | 0.862 | [0.795, 0.922] |
| clothing_category | baseline_lr | 116 | 0.776 | [0.694, 0.850] |
| clothing_category | prompted | 340 | 0.835 | [0.793, 0.874] |
| clothing_category | finetuned | 338 | 0.885 | [0.851, 0.918] |
| source_test_span | prompted | 846 | 0.903 | [0.879, 0.925] |
| source_test_span | finetuned | 1067 | 0.910 | [0.886, 0.931] |
