# Extension 2 measured results

Three RoBERTa-base models were trained once each on Colab (NVIDIA L4), using
`code/scripts/run_ext2.sh` at commit `66a3a5d` with the baseline's settings (3 epochs,
learning rate 2e-5, batch 16, max length 128, seed 42, FP16). The best epoch was
chosen by PAWS dev accuracy. The plan behind the runs is in
[docs/extension2.md](../../code/docs/extension2.md).

The baseline and Extension 1 columns are the archived predictions in
`output/m3/`, so all five models are scored on identical files.

| Run | Synthetic pairs in training | Edit types in training | Epoch kept | PAWS dev accuracy |
|---|---:|---|---:|---:|
| `ext2-all` | 6,720 | all seven | 2 | 0.9460 |
| `ext2-all-matched` | 1,918 | all seven | 3 | 0.9487 |
| `ext2-heldout` | 3,840 | negation, antonym, role swap, entity | 3 | 0.9445 |

## Test accuracy (%)

| Dataset | Pairs | Baseline | Ext. 1 | ext2-all | ext2-all-matched | ext2-heldout |
|---|---:|---:|---:|---:|---:|---:|
| PAWS test | 8,000 | 93.60 | 93.85 | 94.12 | 94.04 | 93.54 |
| Synthetic factual test | 840 | 62.14 | 72.38 | 100.00 | 99.88 | 79.76 |
| Synthetic challenge | 1,400 | 62.29 | 73.07 | 99.86 | 99.14 | 77.93 |
| Sentence Smith ChatGPT-source | 17,944 | 52.22 | 60.66 | 61.83 | 61.89 | 56.60 |

F1, per-edit-type tables and changes against the baseline are in
`test/comparison.md` (and `dev/comparison.md` for development data).

## Files

| Path | Contents |
|---|---|
| `dev/`, `test/` | `comparison.md`, `scores.json`, and `changed_pairs.tsv` (every pair a model got right that the baseline got wrong, or the reverse, with sentences and edit type). |
| `predictions/dev/`, `predictions/test/` | Label predictions for each run and dataset, and `<run>-run.json` with checkpoint and data hashes and the prediction commands. Paths in those records are Colab paths. |
| `logs/` | Training logs with dev accuracy per epoch. |
| `mixtures/` | Summaries of the three training mixtures (counts and SHA-256). Rebuild a mixture with `code/scripts/build_ext2_mixture.py --preset <name>`. |

Regenerate the tables without a GPU:

```sh
for S in dev test; do
  python3 code/scripts/compare_runs.py --split $S --output-dir output/ext2/$S \
    --run baseline=output/m3/predictions/m3-$S/m2 --run ext1=output/m3/predictions/m3-$S/m3 \
    --run ext2-all=output/ext2/predictions/$S/ext2-all \
    --run ext2-all-matched=output/ext2/predictions/$S/ext2-all-matched \
    --run ext2-heldout=output/ext2/predictions/$S/ext2-heldout
done
```

Checkpoints (about 500 MB each) are not in Git. They are in the team Drive
folder under `cis5300-m3/cis5300-ext2/checkpoints/` (`roberta-ext2-all`,
`roberta-ext2-all-matched`, `roberta-ext2-heldout`), next to a copy of these files.
