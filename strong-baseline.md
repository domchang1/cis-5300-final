# Strong baseline

The starting strong baseline is a RoBERTa-base cross-encoder: both sentences
enter one model, which predicts label `0` or `1`. This follows the PAWS finding
that modeling sentence structure and pairwise context matters for high-overlap
pairs ([Zhang et al., 2019](https://research.google/pubs/paws-paraphrase-adversaries-from-word-scrambling/)).

The code in `strong-baseline.py` loads a standard pretrained model, fine-tunes
it on PAWS-Wiki train, selects the epoch with highest PAWS-Wiki dev accuracy,
and writes test predictions. It does not implement a published PAWS solution.

```sh
python -m pip install -r requirements.txt
python strong-baseline.py train --train data/paws_wiki/train.tsv --dev data/paws_wiki/dev.tsv
python strong-baseline.py predict --input data/paws_wiki/test.tsv --output predictions/strong-test.tsv
python score.py data/paws_wiki/test.tsv predictions/strong-test.tsv
```

Defaults: `FacebookAI/roberta-base`, 3 epochs, learning rate 2e-5, batch size
16, maximum input length 128 tokens, seed 42. The checkpoint is written to
`checkpoints/roberta-base` and excluded from Git.

**PAWS-Wiki test accuracy:** pending. Training and prediction have not been run
in this scaffold, so no model score is claimed.
