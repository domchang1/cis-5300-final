# Run comparison (dev)

Accuracy and F1 (paraphrase class) in percent. Changes are percentage points against `baseline`.
For edit types, accuracy on a meaning change is the share rejected; on `paraphrase` it is the share accepted.

## Accuracy

| Dataset | N | baseline | ext1 (change) | ext2-heldout (change) | ext2-all (change) | baseline-rule (change) | ext2-all-rule (change) | ext2-heldout-rule (change) | ext3-all (change) | ext3-heldout-agnostic (change) | ext3-heldout (change) | ext3-heldout-typed (change) | ext3-paws (change) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| paws-dev | 8000 | 94.41 | 94.36 (-0.05) | 94.45 (+0.04) | 94.60 (+0.19) | 93.99 (-0.42) | 94.14 (-0.28) | 94.03 (-0.39) | 94.66 (+0.25) | 94.69 (+0.28) | 94.55 (+0.14) | 94.67 (+0.26) | 94.39 (-0.02) |
| facts-dev | 840 | 62.62 | 72.02 (+9.40) | 79.88 (+17.26) | 99.88 (+37.26) | 87.38 (+24.76) | 100.00 (+37.38) | 100.00 (+37.38) | 99.88 (+37.26) | 85.95 (+23.33) | 82.50 (+19.88) | 80.00 (+17.38) | 59.64 (-2.98) |

## F1

| Dataset | N | baseline | ext1 (change) | ext2-heldout (change) | ext2-all (change) | baseline-rule (change) | ext2-all-rule (change) | ext2-heldout-rule (change) | ext3-all (change) | ext3-heldout-agnostic (change) | ext3-heldout (change) | ext3-heldout-typed (change) | ext3-paws (change) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| paws-dev | 8000 | 93.83 | 93.79 (-0.04) | 93.86 (+0.03) | 93.94 (+0.11) | 93.32 (-0.52) | 93.38 (-0.45) | 93.34 (-0.49) | 94.08 (+0.25) | 94.11 (+0.27) | 93.95 (+0.12) | 94.08 (+0.25) | 93.80 (-0.03) |
| facts-dev | 840 | 72.79 | 78.14 (+5.35) | 83.25 (+10.46) | 99.88 (+27.09) | 88.79 (+16.00) | 100.00 (+27.21) | 100.00 (+27.21) | 99.88 (+27.09) | 87.68 (+14.89) | 85.11 (+12.32) | 83.33 (+10.54) | 70.65 (-2.14) |

## facts-dev: by edit type

| Edit type | N | baseline | ext1 (change) | ext2-heldout (change) | ext2-all (change) | baseline-rule (change) | ext2-all-rule (change) | ext2-heldout-rule (change) | ext3-all (change) | ext3-heldout-agnostic (change) | ext3-heldout (change) | ext3-heldout-typed (change) | ext3-paws (change) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| antonym | 60 | 1.67 | 100.00 (+98.33) | 100.00 (+98.33) | 100.00 (+98.33) | 1.67 (+0.00) | 100.00 (+98.33) | 100.00 (+98.33) | 100.00 (+98.33) | 100.00 (+98.33) | 100.00 (+98.33) | 100.00 (+98.33) | 6.67 (+5.00) |
| date | 60 | 0.00 | 0.00 (+0.00) | 0.00 (+0.00) | 100.00 (+100.00) | 100.00 (+100.00) | 100.00 (+100.00) | 100.00 (+100.00) | 100.00 (+100.00) | 3.33 (+3.33) | 0.00 (+0.00) | 0.00 (+0.00) | 5.00 (+5.00) |
| entity | 60 | 76.67 | 68.33 (-8.33) | 100.00 (+23.33) | 100.00 (+23.33) | 76.67 (+0.00) | 100.00 (+23.33) | 100.00 (+23.33) | 100.00 (+23.33) | 100.00 (+23.33) | 100.00 (+23.33) | 100.00 (+23.33) | 90.00 (+13.33) |
| modality | 60 | 1.67 | 0.00 (-1.67) | 16.67 (+15.00) | 100.00 (+98.33) | 100.00 (+98.33) | 100.00 (+98.33) | 100.00 (+98.33) | 100.00 (+98.33) | 100.00 (+98.33) | 55.00 (+53.33) | 20.00 (+18.33) | 5.00 (+3.33) |
| negation | 60 | 45.00 | 100.00 (+55.00) | 100.00 (+55.00) | 100.00 (+55.00) | 100.00 (+55.00) | 100.00 (+55.00) | 100.00 (+55.00) | 100.00 (+55.00) | 100.00 (+55.00) | 100.00 (+55.00) | 100.00 (+55.00) | 1.67 (-43.33) |
| number | 60 | 6.67 | 0.00 (-6.67) | 1.67 (-5.00) | 98.33 (+91.67) | 100.00 (+93.33) | 100.00 (+93.33) | 100.00 (+93.33) | 98.33 (+91.67) | 0.00 (-6.67) | 0.00 (-6.67) | 0.00 (-6.67) | 1.67 (-5.00) |
| paraphrase | 420 | 100.00 | 100.00 (+0.00) | 100.00 (+0.00) | 100.00 (+0.00) | 100.00 (+0.00) | 100.00 (+0.00) | 100.00 (+0.00) | 100.00 (+0.00) | 100.00 (+0.00) | 100.00 (+0.00) | 100.00 (+0.00) | 97.14 (-2.86) |
| role_swap | 60 | 45.00 | 40.00 (-5.00) | 100.00 (+55.00) | 100.00 (+55.00) | 45.00 (+0.00) | 100.00 (+55.00) | 100.00 (+55.00) | 100.00 (+55.00) | 100.00 (+55.00) | 100.00 (+55.00) | 100.00 (+55.00) | 45.00 (+0.00) |

## Pairs whose correctness changed

Counts of pairs the reference (`baseline`) got wrong and the run got right (fixed), and the reverse (broken). Details are in `changed_pairs.tsv`.

| Dataset | Run | Fixed | Broken |
|---|---|---:|---:|
| paws-dev | ext1 | 99 | 103 |
| paws-dev | ext2-heldout | 106 | 103 |
| paws-dev | ext2-all | 133 | 118 |
| paws-dev | baseline-rule | 8 | 42 |
| paws-dev | ext2-all-rule | 136 | 158 |
| paws-dev | ext2-heldout-rule | 113 | 144 |
| paws-dev | ext3-all | 129 | 109 |
| paws-dev | ext3-heldout-agnostic | 103 | 81 |
| paws-dev | ext3-heldout | 104 | 93 |
| paws-dev | ext3-heldout-typed | 104 | 83 |
| paws-dev | ext3-paws | 91 | 93 |
| facts-dev | ext1 | 99 | 20 |
| facts-dev | ext2-heldout | 149 | 4 |
| facts-dev | ext2-all | 313 | 0 |
| facts-dev | baseline-rule | 208 | 0 |
| facts-dev | ext2-all-rule | 314 | 0 |
| facts-dev | ext2-heldout-rule | 314 | 0 |
| facts-dev | ext3-all | 313 | 0 |
| facts-dev | ext3-heldout-agnostic | 200 | 4 |
| facts-dev | ext3-heldout | 172 | 5 |
| facts-dev | ext3-heldout-typed | 151 | 5 |
| facts-dev | ext3-paws | 23 | 48 |
