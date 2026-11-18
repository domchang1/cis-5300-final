# Milestone 2: evaluation and baselines

## Evaluation measure

We use accuracy on binary paraphrase labels. Given N gold labels and N system
predictions, accuracy is the number of matching labels divided by N. PAWS-Wiki
provides the shared train/dev/test split for the initial comparison
([Zhang et al., 2019](https://research.google/pubs/paws-paraphrase-adversaries-from-word-scrambling/)).
The same `score.py` scores both baselines by pair ID.

## Baselines and results

| System | PAWS-Wiki test accuracy |
|---|---:|
| Training-set majority label (`0`) | 0.5580 |
| RoBERTa-base cross-encoder | Pending model run |

The majority baseline predicts `0` for every test example. Its 0.5580 accuracy
comes from 4,464 negative labels among 8,000 PAWS-Wiki test pairs.

The strong baseline jointly encodes each sentence pair and fine-tunes a
pretrained RoBERTa-base classifier on PAWS-Wiki train. The highest-accuracy
epoch on PAWS-Wiki dev is saved, then used once on PAWS-Wiki test. The model
result must be filled in after training; no estimate from literature should be
substituted for a measured score.

## Next step

Our later fact-sensitive diagnostic set will pair valid rewrites with
meaning-changing edits of roles, dates, numbers, entities, negation, and
modality. We will report performance by edit type because an overall PAWS score
cannot isolate these failures.
