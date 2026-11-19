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
| RoBERTa-base cross-encoder | 0.9464 | 0.9401 | 0.9399 | 0.9324 |

The majority baseline predicts `0` for every pair. Its test accuracy comes from
4,464 negative labels among 8,000 PAWS-Wiki test pairs; its F1 is 0 because it
never predicts a paraphrase.

The strong baseline jointly encodes each sentence pair and fine-tunes a
pretrained RoBERTa-base classifier on PAWS-Wiki train (3 epochs, peak learning
rate 2e-5 with 6% linear warmup and linear decay, batch size 16, maximum length
128). The highest-accuracy epoch on PAWS-Wiki dev is saved, then used once on
PAWS-Wiki test. Dev accuracy by epoch was 0.9309,
0.9464 and 0.9433, so the epoch-2 checkpoint was kept. A first run without warmup
collapsed to predicting `0` for every pair, so warmup is needed for this setup.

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

## Diagnostic results

The strong baseline's PAWS score hides large gaps on factual edits. On Sentence
Smith (`chatgpt_source.tsv`, 17,944 pairs, never used for training) it reaches
only 0.5091 accuracy and 0.5612 F1:

| Edit type | Gold label | Pairs | RoBERTa accuracy |
|---|---:|---:|---:|
| paraphrase | 1 | 6,488 | 0.8681 |
| RS (role swap) | 0 | 1,757 | 0.7769 |
| RD | 0 | 1,100 | 0.2727 |
| hypernym | 0 | 939 | 0.2673 |
| polarity_negation | 0 | 4,182 | 0.2147 |
| antonym | 0 | 3,478 | 0.1984 |

Role swaps, which PAWS was built around, are mostly caught. Negations and antonyms,
which change meaning while keeping almost every word, are accepted as paraphrases
about four times in five. This is the failure our project targets. The majority
baseline shows why per-type accuracy must be read next to rewrite accuracy: it
scores 1.0 on every meaning-changing type and 0.0 on rewrites.

Sentence Smith edits are machine-generated and can change more than one fact, so
we will hand-check a sample of the errors before drawing finer conclusions.

## Next step

Milestone 3 adds the Sentence-BERT and QQP-only baselines and our first fix:
fine-tuning on PAWS mixed with hard negatives of these edit types, tested on
held-out edit types and on the PAWS-Wiki test set.
