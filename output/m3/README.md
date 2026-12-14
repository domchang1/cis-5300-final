# Milestone 3 measured results

This folder archives one paired comparison of a PAWS-only RoBERTa-base
classifier and the targeted-augmentation extension. Both models were trained
from FacebookAI/roberta-base with the repository trainer. The extension uses
the 51,321-row PAWS-plus-targeted training mixture; the baseline was retrained
on PAWS only for this comparison. It is **not** the original Milestone 2
checkpoint, so use these paired numbers when describing the extension.

The predictions were produced with repository commit
`44e2677f412ca0c328227765cd05323c9bb7a356`. Each model was trained
once, and both selected epoch 3 using PAWS development accuracy. Development
and test inference used the same batch size (16), maximum length (128), and
requested FP16 setting. See `predictions/m3-dev/run.json` and
`predictions/m3-test/run.json` for model and data hashes, commands, package
versions, and the original Colab paths. Those paths identify the run environment
and are not portable local paths.

## Test results

Accuracy and positive-class F1 are fractions. Changes are extension minus
PAWS-only baseline in percentage points.

| Dataset | Pairs | Baseline accuracy | Extension accuracy | Accuracy change | Baseline F1 | Extension F1 |
|---|---:|---:|---:|---:|---:|---:|
| PAWS test | 8,000 | 0.9360 | 0.9385 | +0.25 pp | 0.9293 | 0.9318 |
| Synthetic factual test | 840 | 0.6214 | 0.7238 | +10.24 pp | 0.7254 | 0.7836 |
| Synthetic challenge | 1,400 | 0.6229 | 0.7307 | +10.79 pp | 0.7259 | 0.7878 |
| Sentence Smith ChatGPT-source | 17,944 | 0.5222 | 0.6066 | +8.43 pp | 0.5785 | 0.6131 |

The synthetic test gain is concentrated in negation and antonym pairs, the
categories added to training. On its 60 negation and 60 antonym negative pairs,
accuracy rose from 0.5000 to 1.0000 and from 0.0167 to 1.0000,
respectively. Date, number, modality, and role-swap negatives remain weak; the
extension correctly rejects 188 of the 420 synthetic factual negatives.
All 420 synthetic positive controls are accepted by both models.

Sentence Smith shows transfer beyond the team's generator: polarity-negation
accuracy rises from 0.2284 to 0.4593 and antonym accuracy from 0.2151 to
0.3844. There is a tradeoff: accuracy on its valid paraphrases falls from
0.9066 to 0.8621. The extension therefore improves targeted rejection but
does not solve strict fact-sensitive paraphrase detection overall. The PAWS
test change is small (+0.25 pp); one run per model does not establish
repeatability across random seeds.

PAWS development accuracy is 0.9441 for the retrained baseline and 0.9436
for the extension. Full development, test, and per-edit tables are in the
`comparison.md` files below.

## Files and verification

- `train_roberta-base-retrained.log` and `train_roberta-targeted.log`:
  training output and selected development checkpoints.
- `predictions/m3-dev/` and `predictions/m3-test/`: prediction TSVs,
  `comparison.md`, `scores.tsv`, `scores.json`, and `run.json`.
- Prediction TSVs contain pair IDs and labels and can be scored with
  `code/score.py`. For example, from the repository root:

      python score.py data/paws_wiki/test.tsv results/m3/predictions/m3-test/m3-paws-test.tsv --metric both

The saved scores were independently recomputed against the repository gold
files before archiving. Prediction file hashes and gold file hashes matched
the records in `run.json`. The model files were not supplied with this results
folder, so their recorded weight hashes and the inference itself were not
independently replayed.

## Interpretation and storage

The synthetic data is template generated. Its structural checks are not
independent semantic annotation, and the committed review queue remains
unannotated. Sentence Smith is an external diagnostic reused after it helped
motivate the extension; it is not a newly untouched test set. PARAPHRASUS was
not evaluated in this run.

Model checkpoints are not in Git. Keep the full model and tokenizer folders
in shared project storage if the team needs to rerun inference; their recorded
SHA-256 hashes are in each `run.json`. The one-page Milestone 3 report and draft
slides are separate deliverables and are not included here.
