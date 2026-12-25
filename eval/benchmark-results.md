# Benchmark summary

Runs: 45 records, 45 scores, run ID(s): 2026-12-23T13-07-23-584Z

## Quality

| Mode | Succeeded | Page match | Correctness (0–2) | Faithfulness (0–2) | Correct abstentions | False abstentions |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 15/15 | 8/12 (67%) | 1.73 | 1.80 | 3/3 (100%) | 2/12 (17%) |
| corrective | 15/15 | 10/12 (83%) | 2.00 | 1.93 | 3/3 (100%) | 0/12 (0%) |
| vectorless | 15/15 | 12/12 (100%) | 2.00 | 2.00 | 3/3 (100%) | 0/12 (0%) |

Page match counts answerable questions only. Correct abstentions: abstained on unanswerable questions. False abstentions: abstained on answerable ones.

## Latency and tokens (averages per question)

| Mode | Retrieval ms | Generation ms | Total ms | Retrieval LLM tokens | Generation tokens | All LLM tokens | Embedding tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 277 | 1267 | 1544 | 0 | 1432 | 1432 | 19 |
| corrective | 4677 | 1307 | 5984 | 2917 | 1562 | 4479 | 200 |
| vectorless | 3179 | 1277 | 4456 | 3159 | 3042 | 6201 | 0 |

## Correctness by category

| Category | baseline | corrective | vectorless |
| --- | --- | --- | --- |
| direct | 2.00 (n=5) | 2.00 (n=5) | 2.00 (n=5) |
| paraphrased | 1.00 (n=4) | 2.00 (n=4) | 2.00 (n=4) |
| multi-section | 2.00 (n=3) | 2.00 (n=3) | 2.00 (n=3) |
| unanswerable | 2.00 (n=3) | 2.00 (n=3) | 2.00 (n=3) |

## Missing or failed records

None.

