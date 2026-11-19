# Strong baseline

The strong baseline is a RoBERTa-base cross-encoder: both sentences enter one
model, which predicts label `0` or `1`. This follows the PAWS finding that
modeling sentence structure and pairwise context matters for high-overlap pairs
([Zhang et al., 2019](https://research.google/pubs/paws-paraphrase-adversaries-from-word-scrambling/)).

`strong-baseline.py` loads a standard pretrained model, fine-tunes it on
PAWS-Wiki train, keeps the epoch with the highest PAWS-Wiki dev accuracy, and
writes predictions for any TSV with `id` or `pair_id`, `sentence1` and `sentence2`
(PAWS, Sentence Smith and PARAPHRASUS files all work). It does not implement a
published PAWS solution.

```sh
python -m pip install -r requirements.txt
python strong-baseline.py train --train data/paws_wiki/train.tsv --dev data/paws_wiki/dev.tsv --fp16
python strong-baseline.py predict --input data/paws_wiki/dev.tsv --output predictions/strong-dev.tsv --fp16
python strong-baseline.py predict --input data/paws_wiki/test.tsv --output predictions/strong-test.tsv --fp16
python score.py data/paws_wiki/test.tsv predictions/strong-test.tsv --metric both
```

Defaults: `FacebookAI/roberta-base`, 3 epochs, AdamW (weight decay 0.01) with peak
learning rate 2e-5, linear warmup over the first 6% of steps then linear decay to 0
(the RoBERTa fine-tuning recipe), gradient clipping at 1.0, batch size 16, maximum
input length 128 tokens, seed 42. Without warmup the model collapsed to predicting
`0` for every pair in our first run (dev accuracy 0.5576, F1 0).
`--fp16` turns on mixed precision on a CUDA GPU and is ignored elsewhere. The
checkpoint is written to `checkpoints/roberta-base` and excluded from Git. Training
prints dev accuracy and F1 after each epoch.

| Split | Accuracy | F1 (label 1) |
|---|---:|---:|
| PAWS-Wiki dev (best epoch) | TBD | TBD |
| PAWS-Wiki test | TBD | TBD |

Fill these in from the training log and `score.py`; do not substitute numbers
from the literature.
