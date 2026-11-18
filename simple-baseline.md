# Simple baseline

The baseline counts labels in the PAWS-Wiki training split and predicts the
more frequent label for every test pair. Ties resolve to `0`. The attached
training data has 27,572 label `0` pairs and 21,829 label `1` pairs, so the
prediction for each test pair is `0`.

```sh
mkdir -p predictions
python simple-baseline.py --train data/paws_wiki/train.tsv --input data/paws_wiki/test.tsv --output predictions/simple-test.tsv
python score.py data/paws_wiki/test.tsv predictions/simple-test.tsv
```

Sample prediction rows:

```text
id\tlabel
1\t0
2\t0
```

**PAWS-Wiki test accuracy:** 0.5580 (4,464 correct out of 8,000). This is a
sanity-check baseline, not evidence of sensitivity to factual changes.
