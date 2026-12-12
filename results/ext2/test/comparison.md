# Run comparison (test)

Accuracy and F1 (paraphrase class) in percent. Changes are percentage points against `baseline`.
For edit types, accuracy on a meaning change is the share rejected; on `paraphrase` it is the share accepted.

## Accuracy

| Dataset | N | baseline | ext1 (change) | ext2-all (change) | ext2-all-matched (change) | ext2-heldout (change) |
|---|---:|---:|---:|---:|---:|---:|
| paws-test | 8000 | 93.60 | 93.85 (+0.25) | 94.12 (+0.52) | 94.04 (+0.44) | 93.54 (-0.06) |
| facts-test | 840 | 62.14 | 72.38 (+10.24) | 100.00 (+37.86) | 99.88 (+37.74) | 79.76 (+17.62) |
| facts-challenge | 1400 | 62.29 | 73.07 (+10.79) | 99.86 (+37.57) | 99.14 (+36.86) | 77.93 (+15.64) |
| sentence-smith-chatgpt | 17944 | 52.22 | 60.66 (+8.43) | 61.83 (+9.60) | 61.89 (+9.66) | 56.60 (+4.38) |

## F1

| Dataset | N | baseline | ext1 (change) | ext2-all (change) | ext2-all-matched (change) | ext2-heldout (change) |
|---|---:|---:|---:|---:|---:|---:|
| paws-test | 8000 | 92.93 | 93.18 (+0.25) | 93.39 (+0.46) | 93.37 (+0.44) | 92.85 (-0.08) |
| facts-test | 840 | 72.54 | 78.36 (+5.82) | 100.00 (+27.46) | 99.88 (+27.34) | 83.17 (+10.63) |
| facts-challenge | 1400 | 72.59 | 78.78 (+6.20) | 99.86 (+27.27) | 99.15 (+26.56) | 81.92 (+9.33) |
| sentence-smith-chatgpt | 17944 | 57.85 | 61.31 (+3.46) | 62.26 (+4.41) | 62.05 (+4.21) | 59.78 (+1.93) |

## facts-test: by edit type

| Edit type | N | baseline | ext1 (change) | ext2-all (change) | ext2-all-matched (change) | ext2-heldout (change) |
|---|---:|---:|---:|---:|---:|---:|
| antonym | 60 | 1.67 | 100.00 (+98.33) | 100.00 (+98.33) | 100.00 (+98.33) | 100.00 (+98.33) |
| date | 60 | 0.00 | 0.00 (+0.00) | 100.00 (+100.00) | 100.00 (+100.00) | 0.00 (+0.00) |
| entity | 60 | 68.33 | 68.33 (+0.00) | 100.00 (+31.67) | 100.00 (+31.67) | 100.00 (+31.67) |
| modality | 60 | 1.67 | 0.00 (-1.67) | 100.00 (+98.33) | 100.00 (+98.33) | 16.67 (+15.00) |
| negation | 60 | 50.00 | 100.00 (+50.00) | 100.00 (+50.00) | 100.00 (+50.00) | 100.00 (+50.00) |
| number | 60 | 1.67 | 0.00 (-1.67) | 100.00 (+98.33) | 98.33 (+96.67) | 0.00 (-1.67) |
| paraphrase | 420 | 100.00 | 100.00 (+0.00) | 100.00 (+0.00) | 100.00 (+0.00) | 100.00 (+0.00) |
| role_swap | 60 | 46.67 | 45.00 (-1.67) | 100.00 (+53.33) | 100.00 (+53.33) | 100.00 (+53.33) |

## facts-challenge: by edit type

| Edit type | N | baseline | ext1 (change) | ext2-all (change) | ext2-all-matched (change) | ext2-heldout (change) |
|---|---:|---:|---:|---:|---:|---:|
| antonym | 100 | 0.00 | 100.00 (+100.00) | 98.00 (+98.00) | 89.00 (+89.00) | 89.00 (+89.00) |
| date | 100 | 0.00 | 0.00 (+0.00) | 100.00 (+100.00) | 100.00 (+100.00) | 0.00 (+0.00) |
| entity | 100 | 82.00 | 82.00 (+0.00) | 100.00 (+18.00) | 100.00 (+18.00) | 100.00 (+18.00) |
| modality | 100 | 0.00 | 0.00 (+0.00) | 100.00 (+100.00) | 100.00 (+100.00) | 2.00 (+2.00) |
| negation | 100 | 42.00 | 100.00 (+58.00) | 100.00 (+58.00) | 100.00 (+58.00) | 100.00 (+58.00) |
| number | 100 | 6.00 | 0.00 (-6.00) | 100.00 (+94.00) | 99.00 (+93.00) | 0.00 (-6.00) |
| paraphrase | 700 | 99.86 | 100.00 (+0.14) | 100.00 (+0.14) | 100.00 (+0.14) | 100.00 (+0.14) |
| role_swap | 100 | 43.00 | 41.00 (-2.00) | 100.00 (+57.00) | 100.00 (+57.00) | 100.00 (+57.00) |

## sentence-smith-chatgpt: by edit type

| Edit type | N | baseline | ext1 (change) | ext2-all (change) | ext2-all-matched (change) | ext2-heldout (change) |
|---|---:|---:|---:|---:|---:|---:|
| RD | 1100 | 23.36 | 31.36 (+8.00) | 39.45 (+16.09) | 41.64 (+18.27) | 28.64 (+5.27) |
| RS | 1757 | 74.45 | 77.29 (+2.85) | 81.84 (+7.40) | 81.27 (+6.83) | 76.89 (+2.45) |
| antonym | 3478 | 21.51 | 38.44 (+16.94) | 38.18 (+16.68) | 37.26 (+15.76) | 30.88 (+9.37) |
| hypernym | 939 | 23.54 | 35.14 (+11.61) | 37.70 (+14.16) | 41.00 (+17.47) | 29.82 (+6.28) |
| paraphrase | 6488 | 90.66 | 86.21 (-4.45) | 87.08 (-3.58) | 86.19 (-4.47) | 89.20 (-1.46) |
| polarity_negation | 4182 | 22.84 | 45.93 (+23.10) | 45.19 (+22.36) | 46.53 (+23.70) | 32.28 (+9.45) |

## Pairs whose correctness changed

Counts of pairs the reference (`baseline`) got wrong and the run got right (fixed), and the reverse (broken). Details are in `changed_pairs.tsv`.

| Dataset | Run | Fixed | Broken |
|---|---|---:|---:|
| paws-test | ext1 | 140 | 120 |
| paws-test | ext2-all | 162 | 120 |
| paws-test | ext2-all-matched | 133 | 98 |
| paws-test | ext2-heldout | 114 | 119 |
| facts-test | ext1 | 98 | 12 |
| facts-test | ext2-all | 318 | 0 |
| facts-test | ext2-all-matched | 317 | 0 |
| facts-test | ext2-heldout | 150 | 2 |
| facts-challenge | ext1 | 171 | 20 |
| facts-challenge | ext2-all | 526 | 0 |
| facts-challenge | ext2-all-matched | 516 | 0 |
| facts-challenge | ext2-heldout | 225 | 6 |
| sentence-smith-chatgpt | ext1 | 2357 | 844 |
| sentence-smith-chatgpt | ext2-all | 2523 | 800 |
| sentence-smith-chatgpt | ext2-all-matched | 2578 | 844 |
| sentence-smith-chatgpt | ext2-heldout | 1629 | 843 |
