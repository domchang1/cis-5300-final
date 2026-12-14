# Extension 2: edit-type coverage

Planning notes and run instructions for the second extension. Numbers quoted
here come from `output/m3/` (paired baseline vs. Extension 1, test split).

**Status:** all three runs were trained and evaluated on Dec 11, 2026. Measured
results are archived in [results/ext2/](../../output/ext2/README.md).

## Why

Extension 1 added 1,920 synthetic negation and antonym pairs to PAWS training.
It fixed exactly those two types and nothing else:

| Synthetic test, edit type (60 negatives each) | Baseline | Extension 1 |
|---|---:|---:|
| negation | 50.0% rejected | 100.0% |
| antonym | 1.7% | 100.0% |
| role swap | 46.7% | 45.0% |
| entity | 68.3% | 68.3% |
| date | 0.0% | 0.0% |
| number | 1.7% | 0.0% |
| modality | 1.7% | 0.0% |
| valid rewrites (420, % accepted) | 100.0% | 100.0% |

The challenge set shows the same pattern. So learning negation and antonyms
did not transfer to the other five edit types: a changed year, a changed
duration, or "it is possible that" are still accepted as paraphrases almost
every time. Extension 1 also cost 4.5 points of valid-rewrite acceptance on
Sentence Smith (90.7% to 86.2%).

## Questions

1. **Coverage.** If training includes all seven edit types, does the model
   learn to reject date, number, modality, role-swap and entity edits too,
   without losing PAWS accuracy or valid-rewrite acceptance?
2. **More types or more data?** The full synthetic set is 3.5 times larger than
   Extension 1's. Spreading Extension 1's budget (1,920 pairs) over all seven
   types separates "more kinds of edits" from "more synthetic data".
3. **Transfer.** If a model trains on four edit types, does it reject the three
   it never saw? Extension 1 suggests not, but it saw only two closely related
   types. (Our Milestone 2 report promised a held-out-type test.)

## Runs

All runs use the baseline's recipe and settings unchanged (RoBERTa-base, 3 epochs,
learning rate 2e-5, 6% warmup, batch 16, max length 128, seed 42, best epoch by
PAWS dev accuracy). Only the training data changes, so differences come from the data.

| Run | Synthetic pairs added | Edit types in training | Answers |
|---|---:|---|---|
| `ext2-all` (main) | 6,720 (480 events) | all seven | Question 1 |
| `ext2-all-matched` | 1,918 (137 events) | all seven | Question 2, compared with Extension 1 (1,920 pairs, two types) |
| `ext2-heldout` | 3,840 (480 events) | negation, antonym, role swap, entity | Question 3: date, number, modality are unseen |

Each included edit type adds its negatives and their matched valid rewrites
(same seed event), so every run adds equal numbers of label 0 and label 1 pairs.
Only the synthetic train split is used; dev, test and challenge stay untouched.

Priority if GPU time is short: `ext2-all`, then `ext2-all-matched`, then
`ext2-heldout`. Each run trains once (3 epochs) on about 51,000–56,000 pairs; the
M2 run took about 5 minutes per epoch on a Colab L4, so plan on roughly 20–25
minutes per run including prediction.

Optional parameter sweep for the report's "how varying a parameter changed
performance" item: the number of seed events, e.g. 60, 120, 240 and 480 with
all seven types (`--max-seeds`), scored on dev only.

## What we expect, and what would count as success

- `ext2-all` should raise rejection of date, number and modality on synthetic
  test and challenge far above 0%. The challenge set uses verbs and sentence
  frames not in training, so it is the fairer synthetic check.
- PAWS test should stay within about half a point of the baseline (93.60%).
- Watch valid-rewrite acceptance on Sentence Smith. If it drops further than
  Extension 1's 86.2%, the model is learning "synthetic-looking sentences differ"
  rather than the edits themselves.
- Sentence Smith has no date, number or modality edits, so evidence for those
  types comes only from our synthetic data. Its role-swap (RS), RD and hypernym
  rows show whether the extra types help or hurt natural text.
- If `ext2-all-matched` does about as well as `ext2-all`, coverage matters more
  than quantity. If it is close to Extension 1, quantity matters.
- If `ext2-heldout` still rejects ~0% of date, number and modality edits, the
  model learns each edit type separately rather than a general notion of "one
  fact changed". That is a useful negative result.

Compare runs on **dev first**. Look at test once, after deciding what to report.

## How to run (Colab, GPU runtime)

```sh
git clone https://github.com/domchang1/cis-5300-final.git
cd cis-5300-final
git checkout main
pip -q install -r code/requirements.txt
bash code/scripts/run_ext2.sh all /content/drive/MyDrive/cis5300-m3/checkpoints
bash code/scripts/run_ext2.sh all-matched /content/drive/MyDrive/cis5300-m3/checkpoints
bash code/scripts/run_ext2.sh heldout /content/drive/MyDrive/cis5300-m3/checkpoints
```

Mount Google Drive first if checkpoints go there (`from google.colab import drive;
drive.mount('/content/drive')`). Each call:

1. builds the training mixture with `code/scripts/build_ext2_mixture.py` and checks
   its SHA-256 against the value in `run_ext2.sh`, so everyone trains on identical data;
2. trains and saves the best checkpoint as `roberta-ext2-<preset>`;
3. predicts dev and test with `code/scripts/predict_run.py` into `predictions/ext2/`;
4. rebuilds `output/ext2/dev/` and `output/ext2/test/` with
   `code/scripts/compare_runs.py`, comparing the archived baseline and Extension 1
   predictions with every Extension 2 run finished so far.

`predictions/` is not tracked by Git and Colab deletes it when the runtime
ends. Before closing the runtime, copy `predictions/ext2/` (predictions, training
logs, run records) and `output/ext2/` to Drive or commit them, as was done for
`output/m3/`.

To re-score without a GPU (for example after copying predictions back):

```sh
python3 code/scripts/compare_runs.py --split test --output-dir output/ext2/test \
  --run baseline=output/m3/predictions/m3-test/m2 \
  --run ext1=output/m3/predictions/m3-test/m3 \
  --run ext2-all=predictions/ext2/test/ext2-all
```

## Outputs and how they map to the final report

| File | Use |
|---|---|
| `output/ext2/test/comparison.md` | Results table with one column per model and changes against the baseline; per-edit-type tables. |
| `output/ext2/dev/comparison.md` | Dev numbers for choosing what to report, and for the optional seed-count sweep. |
| `output/ext2/*/changed_pairs.tsv` | Every pair a run fixed or broke relative to the baseline, with sentences and edit type: material for the error-analysis section. |
| `predictions/ext2/train-ext2-*.log` | Dev accuracy per epoch and the selected epoch. |
| `predictions/ext2/*/ext2-*-run.json` | Checkpoint hashes, data hashes and commands. |

## Caveats to state in the report

- Each configuration is trained once with one seed; small differences (under
  a point on PAWS) may not be repeatable.
- Synthetic test sentences come from the same templates as training, so near-100%
  scores there show the model fits the templates. The challenge set and Sentence
  Smith are the better evidence.
- The synthetic labels are generated, and the 56-pair human review
  (`data/fact_sensitive/human_review/`) has not been completed.

## Reproducibility

Mixture hashes for the committed data (also checked by `run_ext2.sh`):

| Preset | Rows | SHA-256 |
|---|---:|---|
| `all` | 56,121 | `241343cf6745a965e420780083c2e1e286a567f0fca34c7db1ea35eb8acfa701` |
| `all-matched` | 51,319 | `ddcd81d32a096f36cc7b473b404e04fde0f7adfaddddbcdbcbe0270d94967379` |
| `heldout` | 53,241 | `94f7d262f3e4dfac55e149a46d07358db99a0954fe3996e4aa7d0af218028da6` |
| `targeted` (Extension 1) | 51,321 | same rows as `data/training/paws_plus_targeted.tsv` |

Tests: `python3 -m unittest discover -s tests` (no GPU or model download needed).
