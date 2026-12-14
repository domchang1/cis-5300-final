# Extension 3: explicit fact-comparison features

Planning notes and run instructions for the third extension. Numbers quoted
here come from `output/m3/` and `output/ext2/` (test split).

**Status:** all five runs were trained and evaluated on Dec 13, 2026. Measured
results are archived in [results/ext3/](../../output/ext3/README.md).

## Why

Extensions 1 and 2 changed only the training data. They showed that RoBERTa
learns each edit type it is shown and nothing more:

| Synthetic challenge, edit type (100 negatives each) | Baseline | Extension 1 | ext2-all | ext2-heldout |
|---|---:|---:|---:|---:|
| date (unseen by ext2-heldout) | 0.0% rejected | 0.0% | 100.0% | 0.0% |
| number (unseen by ext2-heldout) | 6.0% | 0.0% | 100.0% | 0.0% |
| modality (unseen by ext2-heldout) | 0.0% | 0.0% | 100.0% | 2.0% |
| Sentence Smith, overall accuracy | 52.2% | 60.7% | 61.8% | 56.6% |

Two problems are left. A model trained on four edit types still accepts a
changed year or duration every time, so nothing transfers to unseen types. And
natural text is stuck near 62%: on Sentence Smith even `ext2-all` rejects only
38% of antonym and 45% of negation edits.

Peng, Weir and Weeds (2022), from our Milestone 1 review, attack the same
weakness from the model side. Instead of one holistic comparison, they split
each sentence into predicate-argument spans, align the spans of the two
sentences, and score the aligned parts. Extension 3 gives the cross-encoder the
same kind of explicit comparison, as input features.

A check without any model shows the signal exists. Flagging a pair when the two
sentences disagree on a number, year, negation cue or modal cue fires on every
synthetic date, number, negation and modality edit and on none of the synthetic
valid rewrites. On Sentence Smith it fires on 78% of negation edits and 16% of
valid rewrites; on PAWS dev, on 1.7% of label 0 and 1.2% of label 1. Tables are
in `output/ext3/*/feature_report.md`.

## Questions

1. **Transfer.** With fact-comparison features, does a model trained on four
   edit types reject date, number and modality edits it never saw?
   `ext2-heldout` is the exact control.
2. **Natural text.** Do the features raise Sentence Smith accuracy above
   `ext2-all`'s 61.8% without lowering valid-rewrite acceptance below 87%?
3. **Learned or hard rule?** Does the trained model beat a rule that rejects
   every flagged pair and needs no training?
4. **Which features matter?** Per-type flags, a type-agnostic mismatch signal,
   or alignment statistics.

## Method

`code/scripts/fact_features.py` reads the two sentences only (never the metadata
columns) and compares five fact slots:

| Slot | Extraction | Comparison |
|---|---|---|
| Numbers | Digits and number words, normalized ("thirty-eight" = 38) | Multisets differ |
| Years | Four-digit numbers 1000–2100 | Multisets differ |
| Negation | not, n't, no, never, without, ... | Count parity differs |
| Modality | possible, may, might, could, must, ... | Sets differ |
| Names | Capitalized words after the first | A name on one side is absent from the other |

| Feature family | Features | Purpose |
|---|---|---|
| `typed` | One flag per slot | Says which kind of fact differs |
| `agnostic` | Share of slots that differ; any-difference flag | Same signal for every edit type |
| `align` | Token-alignment statistics from the encoder | Covers antonym, hypernym, role swap |

For `align`, each token is matched to its most similar token in the other
sentence by cosine similarity of final-layer vectors. A token's gap is one minus
that similarity. Per direction the features are the mean gap, the largest gap
and the mean of the three largest gaps.

`code/fact-model.py` joins the feature vector, through a small projection, with the
sentence-pair vector before the classification layers. Its command line matches
`code/strong-baseline.py`.

Differences from Peng et al., to state in the report: tokens are aligned rather
than semantic-role spans (no role labeller is used); each token takes its best
match rather than a one-to-one Hungarian assignment; and the alignment feeds a
trained classifier rather than a thresholded score. The rule is the
training-free counterpart.

## Runs

All runs use the baseline's recipe and settings unchanged (RoBERTa-base, 3 epochs,
learning rate 2e-5, 6% warmup, batch 16, max length 128, seed 42, best epoch by
PAWS dev accuracy). Each trains on the same mixture as its control, so differences
come from the features.

| Run | Training data | Features | Control | Answers |
|---|---|---|---|---|
| `ext3-heldout` (main) | Ext. 2 `heldout` mixture | typed, agnostic, align | `ext2-heldout` | Question 1 |
| `ext3-all` | Ext. 2 `all` mixture | typed, agnostic, align | `ext2-all` | Question 2 |
| `ext3-heldout-agnostic` | `heldout` | agnostic, align | `ext3-heldout` | Question 4 |
| `ext3-heldout-typed` | `heldout` | typed | `ext3-heldout` | Question 4 |
| `ext3-paws` | PAWS only | typed, agnostic, align | baseline | Do features help without synthetic data? |
| `*-rule` (no training) | none | number, year, negation, modality flags | each archived run | Question 3 |

Priority if GPU time is short: the rule (CPU only), `ext3-heldout`, `ext3-all`,
the two ablations, then `ext3-paws`. Each run trains once (3 epochs) on about
49,000–56,000 pairs; plan on roughly 20–25 minutes per run on an L4 including
prediction.

## What we expect, and what would count as success

- `ext3-heldout` should reject well over half of date, number and modality
  edits on the synthetic challenge, where `ext2-heldout` rejects 0–2%.
- In the held-out mixture no pair has a number or year mismatch with label 0,
  and PAWS barely separates the labels on those flags. So `ext3-heldout-typed`
  should not transfer, and `ext3-heldout-agnostic` should.
- PAWS test should stay within about half a point of the baseline (93.60%).
- `ext3-all` should pass 61.8% on Sentence Smith with valid-rewrite acceptance
  at or above 87%.
- If a trained model beats the rule on Sentence Smith while accepting more
  valid rewrites, it has learned when to trust a flag.

Compare runs on **dev first**. Look at test once, after deciding what to report.

## What happened

- Transfer is partial. Modality edits are rejected 59% of the time by
  `ext3-heldout` and 97% by `ext3-heldout-agnostic`, against 2% for the control.
  Date and number edits still pass (0–3% rejected).
- `ext3-heldout-typed` stays at 8% on modality, as expected. Date and number
  staying at zero with the agnostic features was not expected.
- PAWS is preserved by every trained run (93.58–94.25%).
- `ext3-all` reaches 59.67% on Sentence Smith, below `ext2-all`'s 61.83%, with
  88.7% of valid rewrites accepted.
- The rule reaches 68.3–70.9% on Sentence Smith, above every trained model, but
  accepts only 74–77% of valid rewrites and costs about 0.4 points on PAWS.
- `ext3-paws` is below the baseline on Sentence Smith (48.97%).

## How to run

On Modal, all five training runs in parallel (one L4 each):

```sh
bash code/scripts/run_ext3.sh rules          # CPU: flag report and the rule on archived predictions
modal run code/scripts/modal_ext3.py         # or --presets heldout,all for a subset
bash code/scripts/run_ext3.sh compare        # rebuild the tables from predictions/ext3/
```

On Colab (GPU runtime), one run at a time, as for Extension 2:

```sh
git clone https://github.com/domchang1/cis-5300-final.git
cd cis-5300-final
git checkout main
pip -q install -r code/requirements.txt
bash code/scripts/run_ext3.sh heldout /content/drive/MyDrive/cis5300-m3/checkpoints
bash code/scripts/run_ext3.sh all /content/drive/MyDrive/cis5300-m3/checkpoints
```

Presets: `heldout`, `all`, `heldout-agnostic`, `heldout-typed`, `paws`. Each call:

1. builds the training mixture with `code/scripts/build_ext2_mixture.py` and checks
   its SHA-256 against the value in `run_ext3.sh` (`paws` uses PAWS train as is);
2. trains with `code/fact-model.py` and saves the best checkpoint as `roberta-ext3-<preset>`;
3. predicts dev and test with `code/scripts/predict_run.py --predict-script code/fact-model.py`
   into `predictions/ext3/`;
4. rebuilds `output/ext3/dev/` and `output/ext3/test/` with
   `code/scripts/compare_runs.py`, comparing the archived baseline, Extension 1 and
   Extension 2 predictions with every Extension 3 run finished so far.

`predictions/` is not tracked by Git. The Modal launcher copies predictions,
run records and training logs back into `predictions/ext3/` and keeps
checkpoints on the Modal volume `cis5300-ext3`. Copy `predictions/ext3/dev`,
`predictions/ext3/test` and the logs into `output/ext3/` to archive them.

To re-score without a GPU:

```sh
EXT3_PREDICTIONS=output/ext3/predictions bash code/scripts/run_ext3.sh compare
```

## Outputs and how they map to the final report

| File | Use |
|---|---|
| `output/ext3/test/comparison.md` | Results table with one column per model and changes against the baseline; per-edit-type tables. |
| `output/ext3/dev/comparison.md` | Dev numbers for choosing what to report. |
| `output/ext3/*/feature_report.md` | How often each flag fires by dataset and edit type: evidence for which edits the features can and cannot see. |
| `output/ext3/*/changed_pairs.tsv` | Every pair a run fixed or broke relative to the baseline, with sentences and edit type: material for the error-analysis section. |
| `output/ext3/logs/train-ext3-*.log` | Dev accuracy per epoch and the selected epoch. |
| `output/ext3/predictions/*/ext3-*-run.json` | Checkpoint hashes, data hashes and commands. |

The feature-family ablation (`ext3-heldout`, `-agnostic`, `-typed`) covers the
report's "how varying a parameter changed performance" item.

## Caveats to state in the report

- Each configuration is trained once with one seed; small differences (under
  a point on PAWS) may not be repeatable.
- Dev and test predictions were produced in the same job for every run. No run
  was selected or tuned on test, but any follow-up to this extension no longer
  has an untouched test set.
- The Extension 3 models were trained on Modal and the controls on Colab, both
  on an L4 with FP16; library versions may differ between the two.
- The synthetic sentences are template-generated, so the regex flags are exact
  on them and the rule's near-100% there shows the templates are regular.
  Sentence Smith and PAWS are the better evidence.
- Sentence Smith motivated this extension, including the flag check above, so
  it is a reused diagnostic.
- The cue lists are hand-written English; they would not carry over to
  PARAPHRASUS's other languages.

## Reproducibility

Mixture hashes for the committed data (also checked by `run_ext3.sh`), the same
as Extension 2's:

| Preset | Rows | SHA-256 |
|---|---:|---|
| `heldout` (also `heldout-agnostic`, `heldout-typed`) | 53,241 | `94f7d262f3e4dfac55e149a46d07358db99a0954fe3996e4aa7d0af218028da6` |
| `all` | 56,121 | `241343cf6745a965e420780083c2e1e286a567f0fca34c7db1ea35eb8acfa701` |
| `paws` | 49,401 | `data/paws_wiki/train.tsv`, unchanged |

Tests: `python3 -m unittest discover -s tests` (no GPU or model download needed;
the three model tests are skipped when PyTorch is not installed).
