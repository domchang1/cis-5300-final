# Run comparison (dev)

Accuracy and F1 (paraphrase class) in percent. Changes are percentage points against `baseline`.
For edit types, accuracy on a meaning change is the share rejected; on `paraphrase` it is the share accepted.

## Accuracy

| Dataset | N | baseline | ext1 (change) | ext2-all (change) | ext2-all-matched (change) | ext2-heldout (change) |
|---|---:|---:|---:|---:|---:|---:|
| paws-dev | 8000 | 94.41 | 94.36 (-0.05) | 94.60 (+0.19) | 94.88 (+0.46) | 94.45 (+0.04) |
| facts-dev | 840 | 62.62 | 72.02 (+9.40) | 99.88 (+37.26) | 99.76 (+37.14) | 79.88 (+17.26) |

## F1

| Dataset | N | baseline | ext1 (change) | ext2-all (change) | ext2-all-matched (change) | ext2-heldout (change) |
|---|---:|---:|---:|---:|---:|---:|
| paws-dev | 8000 | 93.83 | 93.79 (-0.04) | 93.94 (+0.11) | 94.31 (+0.48) | 93.86 (+0.03) |
| facts-dev | 840 | 72.79 | 78.14 (+5.35) | 99.88 (+27.09) | 99.76 (+26.97) | 83.25 (+10.46) |

## facts-dev: by edit type

| Edit type | N | baseline | ext1 (change) | ext2-all (change) | ext2-all-matched (change) | ext2-heldout (change) |
|---|---:|---:|---:|---:|---:|---:|
| antonym | 60 | 1.67 | 100.00 (+98.33) | 100.00 (+98.33) | 100.00 (+98.33) | 100.00 (+98.33) |
| date | 60 | 0.00 | 0.00 (+0.00) | 100.00 (+100.00) | 100.00 (+100.00) | 0.00 (+0.00) |
| entity | 60 | 76.67 | 68.33 (-8.33) | 100.00 (+23.33) | 100.00 (+23.33) | 100.00 (+23.33) |
| modality | 60 | 1.67 | 0.00 (-1.67) | 100.00 (+98.33) | 100.00 (+98.33) | 16.67 (+15.00) |
| negation | 60 | 45.00 | 100.00 (+55.00) | 100.00 (+55.00) | 100.00 (+55.00) | 100.00 (+55.00) |
| number | 60 | 6.67 | 0.00 (-6.67) | 98.33 (+91.67) | 96.67 (+90.00) | 1.67 (-5.00) |
| paraphrase | 420 | 100.00 | 100.00 (+0.00) | 100.00 (+0.00) | 100.00 (+0.00) | 100.00 (+0.00) |
| role_swap | 60 | 45.00 | 40.00 (-5.00) | 100.00 (+55.00) | 100.00 (+55.00) | 100.00 (+55.00) |

## Pairs whose correctness changed

Counts of pairs the reference (`baseline`) got wrong and the run got right (fixed), and the reverse (broken). Details are in `changed_pairs.tsv`.

| Dataset | Run | Fixed | Broken |
|---|---|---:|---:|
| paws-dev | ext1 | 99 | 103 |
| paws-dev | ext2-all | 133 | 118 |
| paws-dev | ext2-all-matched | 114 | 77 |
| paws-dev | ext2-heldout | 106 | 103 |
| facts-dev | ext1 | 99 | 20 |
| facts-dev | ext2-all | 313 | 0 |
| facts-dev | ext2-all-matched | 312 | 0 |
| facts-dev | ext2-heldout | 149 | 4 |
