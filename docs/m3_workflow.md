# M3 training and comparison

Data preparation can be done without any model checkpoint or GPU. Only the
teammate running predictions needs the M2 model. This experiment trains a new
RoBERTa-base model on augmented data; it does not continue training the M2 model.

## 1. Pull, review, and verify

From the repository root (locally or in a GPU notebook):

```sh
git pull --ff-only
python scripts/prepare_m3_data.py --verify-only
python -m pip install -r requirements.txt
```

Accept or correct the synthetic-data review before training. The committed
review queue is unannotated; no completed human review is claimed. A systematic
error should be fixed in the generator/source examples and the mixture rebuilt.
Do not edit the mixture alone. Its exact 51,321 rows and source hashes are in
`data/training/manifest.json`.

Keep the full M2 `save_pretrained` folder (model weights, config, and tokenizer
files) at `checkpoints/roberta-base`, or supply its actual path with
`--baseline-model`. That folder stays out of Git. Do not retrain M2 if the
original checkpoint is available.

## 2. Train one augmented model

Run in the same supported GPU environment as M2. Requirements now specify
PyTorch >=2.3 for the gradient scaler used by the trainer.

```sh
python -u strong-baseline.py train \
  --train data/training/paws_plus_targeted.tsv \
  --dev data/paws_wiki/dev.tsv \
  --output-dir checkpoints/roberta-targeted \
  --epochs 3 --seed 42 --fp16
```

The trainer loads `FacebookAI/roberta-base`, uses the M2 default learning rate,
batch size, max length, and scheduler, and keeps the epoch with highest PAWS dev
accuracy. Record the training output and keep both full checkpoint folders in
persistent storage. The larger mixture causes slightly more optimization steps
per epoch than PAWS-only training; report that as part of this experiment.

## 3. Check both models on development data

```sh
python scripts/evaluate_m3.py \
  --baseline-model checkpoints/roberta-base \
  --extension-model checkpoints/roberta-targeted \
  --split dev --output-dir predictions/m3-dev --fp16
```

This evaluates PAWS dev and synthetic dev. Use these results to inspect the
workflow and choose any further settings. Do not repeatedly tune on the fixed
test/challenge results. To inspect the planned commands without a GPU/checkpoint,
append `--dry-run`. Omitting `--extension-model` supports baseline-only evaluation.

## 4. Run the fixed comparison

After settings are selected:

```sh
python scripts/evaluate_m3.py \
  --baseline-model checkpoints/roberta-base \
  --extension-model checkpoints/roberta-targeted \
  --split test --output-dir predictions/m3-test --fp16
```

The same settings and examples are used for both models:

| Dataset | Question |
|---|---|
| PAWS test | Is benchmark performance preserved? |
| Synthetic test | Does factual-edit handling improve on new seeds? |
| Synthetic challenge | Does it transfer to held-out predicates and outer frames? |
| Sentence Smith ChatGPT-source | Does it transfer beyond our own generator? |

Sentence Smith was already used to motivate the extension. Interpret it as a
reused external diagnostic, not a newly untouched test. The synthetic challenge
shares edit categories with train; it holds out selected predicates/templates.
PARAPHRASUS is not included in this first evaluation matrix.

## Saved outputs

Each evaluation folder contains:

- One prediction TSV per model and dataset, accepted by `score.py`.
- `comparison.md`: overall accuracy/F1 and per-type accuracy, with M3-minus-M2
  differences in percentage points. Read edit rejection beside paraphrase acceptance.
- `scores.tsv` and `scores.json`: machine-readable scores.
- `run.json`: checkpoint and data hashes, prediction commands, package versions,
  precision/length settings, and Git commit.

The evaluator imports accuracy/F1 from the project's scorer. It refuses to
overwrite an existing run unless `--overwrite` is explicit; a fresh output
directory is preferable for a different experiment. It preflights local checkpoint
files and never substitutes a pretrained model for a missing M2 checkpoint.

To recompute tables from already saved predictions without loading either model:

```sh
python scripts/evaluate_m3.py \
  --baseline-model checkpoints/roberta-base \
  --extension-model checkpoints/roberta-targeted \
  --split test --output-dir predictions/m3-test --score-only
```

Score-only mode records checkpoint identity as unverified in `rescoring.json`:
it cannot prove which model created supplied predictions. It preserves the
original `run.json` from inference.

`predictions/` and `checkpoints/` are Git-ignored. Save the full run folder in
Drive or other persistent project storage. After an actual run, copy the desired
comparison and provenance into the report/submission folder. No measured M3
scores are supplied by this handoff; the 1-page report and slides need real results.
