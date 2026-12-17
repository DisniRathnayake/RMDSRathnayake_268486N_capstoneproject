Embedding model: `sentence-transformers/all-MiniLM-L6-v2`. Seeds: the 33 category names only. tau chosen on 100 tuning reviews: embed 0.45, hybrid 0.55. Pair F1 (category), valid LLM outputs only.

| Method | none | hand taxonomy | embed | hybrid | (all 300: none / hand / embed / hybrid) |
|---|---|---|---|---|---|
| baseline | 0.089 | 0.168 | 0.172 | 0.191 | 0.103 / 0.176 / 0.181 / 0.201 |
| baseline_lr | 0.081 | 0.155 | 0.163 | 0.174 | 0.091 / 0.158 / 0.169 / 0.181 |
| prompted | 0.172 | 0.316 | 0.308 | 0.359 | 0.169 / 0.32 / 0.315 / 0.358 |
| finetuned | 0.251 | 0.405 | 0.361 | 0.434 | 0.252 / 0.394 / 0.374 / 0.433 |

First four columns: 200 held-out reviews (not used to choose tau). Last column: all reviews, includes the tuning half.

Paired bootstrap of the pair-F1 difference on the held-out reviews (positive = first setting better):

| Comparison | F1 first / second | Difference | 95% interval |
|---|---|---|---|
| prompted: embed vs hand | 0.308 / 0.316 | -0.008 | [-0.049, +0.03] |
| prompted: hybrid vs hand | 0.359 / 0.316 | +0.043 | [+0.021, +0.066] |
| prompted: embed vs none | 0.308 / 0.172 | +0.136 | [+0.098, +0.17] |
| finetuned: embed vs hand | 0.361 / 0.405 | -0.044 | [-0.084, -0.008] |
| finetuned: hybrid vs hand | 0.434 / 0.405 | +0.028 | [+0.005, +0.051] |
| finetuned: embed vs none | 0.361 / 0.251 | +0.11 | [+0.065, +0.151] |

Route used by the embed variant (all valid predictions):

| Method | aspect similarity | reason similarity | unmapped |
|---|---|---|---|
| baseline | 188 | 43 | 80 |
| baseline_lr | 187 | 44 | 80 |
| prompted | 559 | 152 | 399 |
| finetuned | 482 | 96 | 143 |
