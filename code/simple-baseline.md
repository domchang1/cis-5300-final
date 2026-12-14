# Simple baseline

The baseline counts labels in the PAWS-Wiki training split and predicts the
more frequent label for every pair. Ties resolve to `0`. The training data has
27,572 label `0` pairs and 21,829 label `1` pairs, so the prediction for every
pair is `0`.

```sh
mkdir -p predictions
python code/simple-baseline.py --train data/paws_wiki/train.tsv --input data/paws_wiki/dev.tsv --output predictions/simple-dev.tsv
python code/simple-baseline.py --train data/paws_wiki/train.tsv --input data/paws_wiki/test.tsv --output predictions/simple-test.tsv
python code/score.py data/paws_wiki/test.tsv predictions/simple-test.tsv --metric both
```

Sample prediction rows:

```text
id\tlabel
1\t0
2\t0
```

| Split | Accuracy | F1 (label 1) |
|---|---:|---:|
| PAWS-Wiki dev | 0.5576 (4,461 / 8,000) | 0.0000 |
| PAWS-Wiki test | 0.5580 (4,464 / 8,000) | 0.0000 |

This is a sanity-check baseline, not evidence of sensitivity to factual changes.
On Sentence Smith (`chatgpt_source.tsv`) it scores 1.0 on every meaning-changing
edit type and 0.0 on valid rewrites, which is why per-type results must always be
read next to the rewrite accuracy.
