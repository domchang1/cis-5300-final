# Fact-sensitive paraphrase detection

Milestone 2 scaffold for binary paraphrase detection. Label `1` means both
sentences have the same meaning; label `0` means a meaning-changing difference.

## Data

`data/` contains the attached archive's PAWS-Wiki, Sentence Smith, and
PARAPHRASUS TSV files. See [data/README.md](data/README.md) for provenance,
overlap, labels, and licensing notes. Only PAWS-Wiki is used by the baseline
commands below. The other sources remain separate for later diagnostics.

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
