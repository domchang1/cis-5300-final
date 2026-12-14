# Majority baseline predictions

Generated for this submission with `code/simple-baseline.py` using only PAWS training labels to choose the constant class (0). Dev and test IDs come from the corresponding input file. These files are separate from the historical neural experiments.

For example, run from the submission root:

```sh
python3 code/simple-baseline.py --train data/paws_wiki/train.tsv --input data/paws_wiki/test.tsv --output predictions/simple-test.tsv
python3 code/score.py output/gold/paws-test.tsv predictions/simple-test.tsv --metric both
```

Expected PAWS test accuracy: 0.5580; positive-class F1: 0.0000. Every majority file is independently checked against training-label counts by `code/scripts/reproduce_results.py`.
