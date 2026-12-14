# Submitted outputs and scoring

All commands below run from the submission root. Scoring uses only Python's standard library. Label 1 is paraphrase; F1 is for label 1.

| Path | Contents |
| --- | --- |
| `gold/` | Exact ID/label copies of all six evaluated gold splits; edit categories retained where supplied. Full input sentences remain under `data/`. |
| `simple/` | Majority predictions for both dev sets and all four test/diagnostic sets. |
| `m3/` | Matched PAWS-only/E1 predictions, scores, logs, and inference records. Historical `m2` filenames identify the matched retrained baseline. |
| `ext2/` | All-type, count-matched, held-out predictions and training records. |
| `ext3/` | Five learned-feature configurations and three inference-only rule controls. |
| `summary/` | Combined dev/test tables, machine-readable metrics, and complete archive-verification record for all 14 systems. |

## Reproduce every score

```sh
python3 code/scripts/reproduce_results.py
```

Expected verification covers 84 prediction files and 518,336 pair-level predictions, including majority. It checks all original model/rule hashes and scores, copied gold equality, ID coverage, per-edit accuracy, and replays each veto. New tables go to `predictions/reproduced/`. The committed summary tables use accuracy in percent and F1 as a fraction; some historical extension tables display F1 in percent, as their captions state.

## Score individual systems

```sh
python3 code/score.py output/gold/paws-test.tsv output/simple/test/majority-paws-test.tsv --metric both
```

```text
accuracy	0.5580
f1	0.0000
```

```sh
python3 code/score.py output/gold/paws-test.tsv output/m3/predictions/m3-test/m3-paws-test.tsv --metric both
```

```text
accuracy	0.9385
f1	0.9318
```

```sh
python3 code/score.py output/gold/sentence-smith-chatgpt.tsv output/ext3/predictions/test/ext2-all-rule-sentence-smith-chatgpt.tsv --metric both
```

```text
accuracy	0.7089
f1	0.6479
```

For category rejection/acceptance rates, add `--group-by edit_type` to the Sentence Smith command. Read the valid-paraphrase acceptance row alongside rejection gains.

## Provenance and limitations

Original non-Markdown archives were moved from `results/` without changing their bytes. Historical absolute commands and old `results/` paths in JSON files are retained as evidence of the original runs; they are not current reproduction commands. Current commands are in [code/README.md](../code/README.md).

Verification reproduces metrics from saved outputs, not training or checkpoint inference. One seed per trained configuration, template-generated labels awaiting independent review, and reused Sentence Smith diagnostics limit conclusions. We do not claim untouched-test selection, multi-seed uncertainty, human validation, or PARAPHRASUS results. Checkpoint hashes are not model weights.
