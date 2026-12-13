# Fact-mismatch flags (test)

Percent of pairs on which each flag fires. `surface` is number, year, negation or
modality; `any` also includes names. `paraphrase` and `label 1` rows are valid
rewrites, where a flag firing is a false alarm.

## paws-test

| Group | N | number | year | negation | modality | name | surface | any |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| label 0 | 4464 | 0.5 | 0.3 | 0.1 | 0.4 | 10.2 | 1.3 | 11.3 |
| label 1 | 3536 | 0.6 | 0.2 | 0.1 | 0.3 | 9.6 | 1.0 | 10.5 |

## facts-test

| Group | N | number | year | negation | modality | name | surface | any |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| antonym | 60 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| date | 60 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 100.0 |
| entity | 60 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 100.0 |
| modality | 60 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 100.0 | 100.0 |
| negation | 60 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 100.0 |
| number | 60 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 100.0 |
| paraphrase | 420 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| role_swap | 60 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## facts-challenge

| Group | N | number | year | negation | modality | name | surface | any |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| antonym | 100 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| date | 100 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 100.0 |
| entity | 100 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 100.0 |
| modality | 100 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 100.0 | 100.0 |
| negation | 100 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 100.0 |
| number | 100 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 100.0 |
| paraphrase | 700 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| role_swap | 100 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## sentence-smith-chatgpt

| Group | N | number | year | negation | modality | name | surface | any |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RD | 1100 | 28.4 | 2.3 | 13.6 | 5.8 | 52.7 | 44.6 | 77.3 |
| RS | 1757 | 20.0 | 1.5 | 6.1 | 5.7 | 52.8 | 29.5 | 64.7 |
| antonym | 3478 | 9.3 | 1.0 | 5.0 | 4.6 | 32.8 | 17.8 | 42.8 |
| hypernym | 939 | 20.7 | 1.4 | 5.1 | 4.0 | 45.6 | 27.8 | 59.3 |
| paraphrase | 6488 | 3.7 | 0.3 | 7.0 | 6.4 | 17.0 | 15.8 | 28.9 |
| polarity_negation | 4182 | 8.7 | 1.1 | 73.0 | 4.1 | 33.6 | 77.7 | 86.5 |
