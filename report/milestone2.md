# Milestone 2: evaluation and baselines

## Evaluation measure

We use accuracy on binary paraphrase labels as the headline measure and, as in
our proposal, also report F1 of the paraphrase class (label `1`). Accuracy is the
number of matching labels divided by N; F1 is 2TP / (2TP + FP + FN). PAWS-Wiki
provides the shared train/dev/test split for the initial comparison
([Zhang et al., 2019](https://research.google/pubs/paws-paraphrase-adversaries-from-word-scrambling/)).
The same `score.py` scores every system by pair ID and can break accuracy down by
edit type for the diagnostic data.

## Baselines and results

| System | Dev acc. | Dev F1 | Test acc. | Test F1 |
|---|---:|---:|---:|---:|
| Training-set majority label (`0`) | 0.5576 | 0.0000 | 0.5580 | 0.0000 |
| RoBERTa-base cross-encoder | TBD | TBD | TBD | TBD |

The majority baseline predicts `0` for every pair. Its test accuracy comes from
4,464 negative labels among 8,000 PAWS-Wiki test pairs; its F1 is 0 because it
never predicts a paraphrase.

The strong baseline jointly encodes each sentence pair and fine-tunes a
pretrained RoBERTa-base classifier on PAWS-Wiki train (3 epochs, peak learning
rate 2e-5 with 6% linear warmup and linear decay, batch size 16, maximum length 128). The highest-accuracy epoch on PAWS-Wiki
dev is saved, then used once on PAWS-Wiki test.

## Changes from the proposal

The proposal listed two more comparison systems: a Sentence-BERT bi-encoder with
a tuned cosine threshold, and the same cross-encoder trained only on QQP. We
move both to Milestone 3, where they will be scored with the same `score.py` on
PAWS-Wiki and on the diagnostic data.

The proposal planned our own diagnostic set for Milestone 1 (about 500 pairs per
edit type, split 80/10/10 by seed). Until it is finished we use Sentence Smith
(Li et al., 2025) as the diagnostic data: its role-swap and negation edits match
two of our edit types, and its `paraphrase` rows give valid rewrites. Number and
date changes, entity substitutions and modality are not covered yet.

## Next step

We will run the strong baseline on Sentence Smith and report accuracy by edit
type next to accuracy on valid rewrites, since an overall PAWS score cannot
isolate these failures. The majority baseline already shows why both are needed:
it scores 1.0 on every meaning-changing edit type and 0.0 on rewrites.
