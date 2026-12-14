# Extension 3 measured results

Five RoBERTa-base models with fact-comparison features were trained once each
on Modal (NVIDIA L4), using `code/scripts/run_ext3.sh` launched by
`code/scripts/modal_ext3.py`, with the baseline's settings (3 epochs, learning rate
2e-5, batch 16, max length 128, seed 42, FP16). The best epoch was chosen by
PAWS dev accuracy. The plan behind the runs is in
[docs/extension3.md](../../code/docs/extension3.md).

The baseline, Extension 1 and Extension 2 columns are the archived predictions
in `output/m3/` and `output/ext2/`, so all models are scored on identical
files. Each Extension 3 run trains on the same mixture as its Extension 2
control; only the feature pathway differs.

| Run | Synthetic pairs in training | Edit types in training | Features | Epoch kept | PAWS dev accuracy |
|---|---:|---|---|---:|---:|
| `ext3-heldout` | 3,840 | negation, antonym, role swap, entity | typed, agnostic, align | 3 | 0.9455 |
| `ext3-heldout-agnostic` | 3,840 | negation, antonym, role swap, entity | agnostic, align | 3 | 0.9469 |
| `ext3-heldout-typed` | 3,840 | negation, antonym, role swap, entity | typed | 3 | 0.9467 |
| `ext3-all` | 6,720 | all seven | typed, agnostic, align | 3 | 0.9466 |
| `ext3-paws` | 0 | none | typed, agnostic, align | 3 | 0.9439 |

## Test accuracy (%)

| Dataset | Pairs | Baseline | Ext. 1 | ext2-heldout | ext2-all | ext3-heldout | ext3-heldout-agnostic | ext3-heldout-typed | ext3-all | ext3-paws |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PAWS test | 8,000 | 93.60 | 93.85 | 93.54 | 94.12 | 93.80 | 93.86 | 94.25 | 94.23 | 93.58 |
| Synthetic factual test | 840 | 62.14 | 72.38 | 79.76 | 100.00 | 83.10 | 85.48 | 80.36 | 99.88 | 59.76 |
| Synthetic challenge | 1,400 | 62.29 | 73.07 | 77.93 | 99.86 | 82.93 | 85.64 | 79.14 | 99.79 | 58.93 |
| Sentence Smith ChatGPT-source | 17,944 | 52.22 | 60.66 | 56.60 | 61.83 | 57.13 | 55.92 | 56.85 | 59.67 | 48.97 |

The `*-rule` runs involve no training. They take an archived run's predictions
and change a prediction to label 0 when the two sentences disagree on a number,
year, negation or modality cue (`code/scripts/rule_veto.py`).

| Dataset | Pairs | Baseline + rule | ext2-heldout + rule | ext2-all + rule |
|---|---:|---:|---:|---:|
| PAWS test | 8,000 | 93.20 | 93.11 | 93.74 |
| Synthetic factual test | 840 | 86.90 | 100.00 | 100.00 |
| Synthetic challenge | 1,400 | 87.43 | 99.21 | 99.86 |
| Sentence Smith ChatGPT-source | 17,944 | 68.26 | 70.18 | 70.89 |

F1, per-edit-type tables and changes against the baseline are in
`test/comparison.md` (and `dev/comparison.md` for development data).

## Files

| Path | Contents |
|---|---|
| `dev/`, `test/` | `comparison.md`, `scores.json`, and `changed_pairs.tsv` (every pair a model got right that the baseline got wrong, or the reverse, with sentences and edit type). `feature_report.md` shows how often each fact-mismatch flag fires, by dataset and edit type. |
| `predictions/dev/`, `predictions/test/` | Label predictions for each run and dataset, and `<run>-run.json` with checkpoint and data hashes and the prediction commands. Paths in those records are Modal container paths. |
| `logs/` | Training logs with the feature families and dev accuracy per epoch. |
| `mixtures/` | Summaries of the two training mixtures (counts and SHA-256), identical to Extension 2's `heldout` and `all`. Rebuild a mixture with `code/scripts/build_ext2_mixture.py --preset <name>`. |

Regenerate the tables without a GPU:

```sh
EXT3_PREDICTIONS=output/ext3/predictions bash code/scripts/run_ext3.sh compare
```

Checkpoints (about 500 MB each) are not in Git. They are on the Modal volume
`cis5300-ext3` under `checkpoints/` (`roberta-ext3-heldout`,
`roberta-ext3-heldout-agnostic`, `roberta-ext3-heldout-typed`,
`roberta-ext3-all`, `roberta-ext3-paws`). Each folder also holds
`fact_head.safetensors` and `fact_config.json`, and loads with
`code/fact-model.py predict`, not `code/strong-baseline.py`.
