# M3 comparison (dev)

Scores are recomputed from prediction TSVs with the project's score.py functions.
Accuracy/F1 are fractions. Deltas are M3 minus M2 in percentage points.

| Dataset | N | M2 accuracy | M3 accuracy | Delta (pp) | M2 F1 | M3 F1 | Delta F1 (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| paws-dev | 8000 | 0.9441 | 0.9436 | -0.05 | 0.9383 | 0.9379 | -0.04 |
| facts-dev | 840 | 0.6262 | 0.7202 | +9.40 | 0.7279 | 0.7814 | +5.35 |

## facts-dev: edit types

Read factual-edit rejection together with acceptance of `paraphrase` rows.

| Edit type | N | M2 accuracy | M3 accuracy | Delta (pp) |
|---|---:|---:|---:|---:|
| antonym | 60 | 0.0167 | 1.0000 | +98.33 |
| date | 60 | 0.0000 | 0.0000 | +0.00 |
| entity | 60 | 0.7667 | 0.6833 | -8.33 |
| modality | 60 | 0.0167 | 0.0000 | -1.67 |
| negation | 60 | 0.4500 | 1.0000 | +55.00 |
| number | 60 | 0.0667 | 0.0000 | -6.67 |
| paraphrase | 420 | 1.0000 | 1.0000 | +0.00 |
| role_swap | 60 | 0.4500 | 0.4000 | -5.00 |
