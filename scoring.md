# Scoring

The primary Milestone 2 metric is **accuracy** on binary paraphrase labels. For
gold labels \(y_i\) and predictions \(\hat y_i\) over \(N\) pairs,

\[
\operatorname{Accuracy} = \frac{1}{N}\sum_{i=1}^{N}\mathbf{1}[y_i=\hat y_i].
\]

Label `1` means paraphrase; label `0` means different meaning. Accuracy is the
standard headline measure used for PAWS paraphrase identification (Zhang,
Baldridge, and He, 2019, [paper](https://research.google/pubs/paws-paraphrase-adversaries-from-word-scrambling/)).

`score.py` accepts a UTF-8, tab-separated gold file and prediction file. Each
needs `id` or `pair_id` plus `label`. The IDs must match exactly; row order need
not match. It prints one number between 0 and 1, rounded to four decimal places.

```sh
python score.py data/paws_wiki/test.tsv predictions/simple-test.tsv
```

Example output after the simple baseline is run:

```text
0.5580
```

The example uses the label counts documented in `data/paws_wiki/README.md`:
4,464 of 8,000 test pairs have label `0`, the majority training label.

For the later fact-sensitive diagnostic set, also report results by edit type
and on valid rewrites. Accuracy on a category containing only label `0` pairs
cannot show whether a system accepts true paraphrases.
