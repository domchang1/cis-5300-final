# M3 comparison (test)

Scores are recomputed from prediction TSVs with the project's score.py functions.
Accuracy/F1 are fractions. Deltas are M3 minus M2 in percentage points.

| Dataset | N | M2 accuracy | M3 accuracy | Delta (pp) | M2 F1 | M3 F1 | Delta F1 (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| paws-test | 8000 | 0.9360 | 0.9385 | +0.25 | 0.9293 | 0.9318 | +0.25 |
| facts-test | 840 | 0.6214 | 0.7238 | +10.24 | 0.7254 | 0.7836 | +5.82 |
| facts-challenge | 1400 | 0.6229 | 0.7307 | +10.79 | 0.7259 | 0.7878 | +6.20 |
| sentence-smith-chatgpt | 17944 | 0.5222 | 0.6066 | +8.43 | 0.5785 | 0.6131 | +3.46 |

## facts-test: edit types

Read factual-edit rejection together with acceptance of `paraphrase` rows.

| Edit type | N | M2 accuracy | M3 accuracy | Delta (pp) |
|---|---:|---:|---:|---:|
| antonym | 60 | 0.0167 | 1.0000 | +98.33 |
| date | 60 | 0.0000 | 0.0000 | +0.00 |
| entity | 60 | 0.6833 | 0.6833 | +0.00 |
| modality | 60 | 0.0167 | 0.0000 | -1.67 |
| negation | 60 | 0.5000 | 1.0000 | +50.00 |
| number | 60 | 0.0167 | 0.0000 | -1.67 |
| paraphrase | 420 | 1.0000 | 1.0000 | +0.00 |
| role_swap | 60 | 0.4667 | 0.4500 | -1.67 |

## facts-challenge: edit types

Read factual-edit rejection together with acceptance of `paraphrase` rows.

| Edit type | N | M2 accuracy | M3 accuracy | Delta (pp) |
|---|---:|---:|---:|---:|
| antonym | 100 | 0.0000 | 1.0000 | +100.00 |
| date | 100 | 0.0000 | 0.0000 | +0.00 |
| entity | 100 | 0.8200 | 0.8200 | +0.00 |
| modality | 100 | 0.0000 | 0.0000 | +0.00 |
| negation | 100 | 0.4200 | 1.0000 | +58.00 |
| number | 100 | 0.0600 | 0.0000 | -6.00 |
| paraphrase | 700 | 0.9986 | 1.0000 | +0.14 |
| role_swap | 100 | 0.4300 | 0.4100 | -2.00 |

## sentence-smith-chatgpt: edit types

Read factual-edit rejection together with acceptance of `paraphrase` rows.

| Edit type | N | M2 accuracy | M3 accuracy | Delta (pp) |
|---|---:|---:|---:|---:|
| RD | 1100 | 0.2336 | 0.3136 | +8.00 |
| RS | 1757 | 0.7445 | 0.7729 | +2.85 |
| antonym | 3478 | 0.2151 | 0.3844 | +16.94 |
| hypernym | 939 | 0.2354 | 0.3514 | +11.61 |
| paraphrase | 6488 | 0.9066 | 0.8621 | -4.45 |
| polarity_negation | 4182 | 0.2284 | 0.4593 | +23.10 |
