# Fact-sensitive paraphrase detection

CIS 5300 final project: binary sentence-pair classification. Label **1** means the sentences express the same claim; label **0** means they differ in meaning. We study whether a PAWS-trained RoBERTa classifier notices controlled factual edits while accepting valid rewrites.

## Submission layout

| Folder | Contents |
| --- | --- |
| [data/](data/README.md) | Original train/dev/test files, synthetic examples, provenance, licenses, and training-mixture manifest. |
| [code/](code/README.md) | Simple/strong baselines, Extensions 1–3, scoring, tests, and step-by-step reproduction commands. |
| [output/](output/README.md) | Archived predictions, gold labels, measured scores, logs, and original run records. |
| [report/](https://github.com/domchang1/cis-5300-final/tree/main/report) | Historical M2 report and the December 13 author-review final draft. |
| [presentation/](https://github.com/domchang1/cis-5300-final/tree/main/presentation) | Instructions for adding the final slides and recording; these deliverables remain pending. |

Extensions 2 and 3 are integrated on `main`; the original extension branches remain in history. [SUBMISSION.md](SUBMISSION.md) maps the remaining delivery tasks to the official rubric. A code/data/output archive can be built without including draft writing or Git history.

## Reproduce the scores without a GPU

Run all commands from this repository's root. Python 3.10+ is recommended. Scoring and archive verification use only the standard library and need no package installation, model download, or checkpoint.

```sh
python3 code/scripts/reproduce_results.py
```

This checks every submitted prediction file against the original gold data, verifies archived hashes and scores, replays the veto, and writes regenerated tables under `predictions/reproduced/`. It fails if the archive no longer matches. The committed combined tables are in [output/summary/test.md](output/summary/test.md) and [output/summary/dev.md](output/summary/dev.md).

Score a single system:

```sh
python3 code/score.py output/gold/paws-test.tsv output/m3/predictions/m3-test/m3-paws-test.tsv --metric both
```

Expected output:

```text
accuracy	0.9385
f1	0.9318
```

## Experiments

| System | PAWS test accuracy | Synthetic challenge accuracy | Sentence Smith accuracy | Sentence Smith F1 |
| --- | ---: | ---: | ---: | ---: |
| Matched PAWS-only baseline | 93.60% | 62.29% | 52.22% | 0.5785 |
| E1: targeted negation/antonym augmentation | 93.85% | 73.07% | 60.66% | 0.6131 |
| E2: all seven edit types | 94.12% | 99.86% | 61.83% | 0.6226 |
| E3: all-type data + comparison features | 94.23% | 99.79% | 59.67% | 0.6139 |
| E2 all + mismatch veto | 93.74% | 99.86% | 70.89% | 0.6479 |

E2 also includes count-matched and held-out-edit controls. E3 includes feature ablations, PAWS-only features, and three inference-only rule controls. All 14 submitted systems, including majority, appear in the combined tables.

The veto's higher Sentence Smith score comes with valid-paraphrase acceptance falling from 87.08% to 74.08%. These are fixed single-seed runs, and Sentence Smith is a reused diagnostic rather than an untouched test. Synthetic labels still await independent human review. Near-perfect synthetic performance does not establish general factual robustness. PARAPHRASUS is collected but was not evaluated. The historical M2 checkpoint is different from the matched PAWS-only baseline used here.

## Train or rerun inference

Follow [code/README.md](code/README.md) for setup, fresh training, checkpoint requirements, and all extension presets. Model weights are not included in Git or the archive. Rescoring saved predictions is separate from reproducing training or checkpoint inference. Exact historical environments are not completely pinned, so retraining may yield different scores.

## Build the required archive

```sh
python3 code/scripts/build_submission.py
```

This creates `dist/cis5300-code-data-output.zip` containing `data/`, `code/`, `output/`, this README, the submission checklist, and a SHA-256 manifest. The ZIP works without a `.git` directory. Submit the **final report PDF, slides PDF, and seven-minute video separately**, alongside this archive in the shared Drive folder. The report currently included here is explicitly a draft, not a completed final submission.
