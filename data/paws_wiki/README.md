# PAWS-Wiki Labeled (Final)

Human-labeled paraphrase pairs with high word overlap (Zhang et al., 2019).

| File | Purpose | Pairs | Label 1 (paraphrase) | Label 0 (not paraphrase) |
|------|---------|-------|------|------|
| train.tsv | train the classifier | 49,401 | 21,829 | 27,572 |
| dev.tsv | choose settings | 8,000 | 3,539 | 4,461 |
| test.tsv | final evaluation only | 8,000 | 3,536 | 4,464 |

Columns (tab-separated, UTF-8, with a header row): `id`, `sentence1`, `sentence2`, `label`.

Sentences contain literal double quotes and are not quoted in the file, so turn
quote handling off when loading:

    pandas.read_csv("train.tsv", sep="\t", quoting=3)

Source: `labeled_final` config of google-research-datasets/paws on Hugging Face,
converted from parquet to TSV with rows and row order unchanged. The Google Storage
link in the PAWS README returned HTTP 403 on 2026-11-04. `dev.tsv` is that release's
`validation` split.

Duplicates: identical pairs occur within splits (train 52, dev 6, test 18) and were
left in place. Some of these repeated pairs carry conflicting labels (train 15,
dev 0, test 5). No sentence appears in more than one split.

Citation: Zhang, Baldridge & He (2019), "PAWS: Paraphrase Adversaries from Word
Scrambling", NAACL.
