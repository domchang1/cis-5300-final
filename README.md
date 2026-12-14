# Fact-sensitive paraphrase detection

Course project for binary paraphrase detection. Label `1` means both
sentences have the same meaning; label `0` means a meaning-changing difference.

## Data

`data/` contains the attached archive's PAWS-Wiki, Sentence Smith, and
PARAPHRASUS TSV files. See [data/README.md](data/README.md) for provenance,
overlap, labels, and licensing notes. Only PAWS-Wiki is used by the baseline
commands below. The other sources remain separate from training; Sentence Smith is used for the M3 diagnostic evaluation.

## Milestone 2 files

- `score.py` and `scoring.md`: accuracy and F1 scorer (with per-edit-type breakdown) and formal definition.
- `simple-baseline.py` and `simple-baseline.md`: majority-label baseline.
- `strong-baseline.py` and `strong-baseline.md`: RoBERTa cross-encoder baseline.
- `report/milestone2.md`, `report/milestone2.tex`, `report/milestone2.pdf`: Milestone 2 report
  (2 pages) with measured results for both baselines and the Sentence Smith diagnostics.

Run the simple baseline:

```sh
mkdir -p predictions
python simple-baseline.py --train data/paws_wiki/train.tsv --input data/paws_wiki/test.tsv --output predictions/simple-test.tsv
python score.py data/paws_wiki/test.tsv predictions/simple-test.tsv --metric both
```

Run the strong baseline using the commands in `strong-baseline.md`. Python 3.10+
and a CUDA GPU are recommended (about an hour on a Colab T4 with `--fp16`). The
checkpoint is not included in the repo.

## Milestone 3 controlled augmentation data

[Data card and usage](data/fact_sensitive/README.md): 9,800 synthetic pairs across
seven factual edit types, with seed/entity-disjoint train/dev/test splits and a
separate predicate/template challenge. `train_targeted.tsv` is a 1,920-pair subset
for the negation/antonym extension. The 56-pair training review queue still needs
independent human annotation.

```sh
python scripts/validate_fact_sensitive.py
python scripts/mix_fact_sensitive.py --output predictions/paws-plus-targeted.tsv
```

Generation rules, source records, reproducibility hashes, validation results and
an exact RoBERTa token-length check are included. All three existing datasets
remain unchanged and the external evaluation data stays out of the training mix.

## Milestone 3 experiment and results

The prepared training mixture is committed at
`data/training/paws_plus_targeted.tsv` (51,321 rows). Verify it with
`python scripts/prepare_m3_data.py --verify-only`.

[Training and evaluation workflow](docs/m3_workflow.md) explains how to
reproduce the comparison. [Measured results](results/m3/README.md) include
training logs, development and test predictions, score tables, and run
provenance. The compared PAWS-only baseline was retrained for M3; it is not
the original M2 checkpoint. Model checkpoints remain outside Git, and the
synthetic review queue still lacks independent human annotation.

## Extension 2: edit-type coverage

Extension 1 fixed negation and antonym edits only; date, number and modality
edits are still accepted as paraphrases almost every time. Extension 2 trains
with all seven synthetic edit types, with a size-matched variant and a
held-out-type variant. [Plan and run instructions](docs/extension2.md);
[measured results](results/ext2/README.md).

```sh
python3 scripts/build_ext2_mixture.py --preset all --output predictions/ext2/paws-plus-all.tsv
bash scripts/run_ext2.sh all        # on a GPU: build, train, predict, compare
```

A blind review sheet for the 56 synthetic review pairs is in
[data/fact_sensitive/human_review/](data/fact_sensitive/human_review/README.md);
score it with `python3 scripts/score_review.py`.

## Extension 3: explicit fact-comparison features

Extensions 1 and 2 changed only the training data, and the model still accepted
edit types it had not been trained on. Extension 3 changes the model: it compares
numbers, years, negation, modality and names across the two sentences, aligns
their tokens (after Peng et al., 2022), and feeds those signals to the classifier
as features. [Plan and run instructions](docs/extension3.md);
[measured results](results/ext3/README.md).

```sh
bash scripts/run_ext3.sh rules      # CPU: flag report and the no-training rule on saved predictions
bash scripts/run_ext3.sh heldout    # on a GPU: build, train, predict, compare
modal run scripts/modal_ext3.py     # or: all five training runs in parallel on Modal
```
