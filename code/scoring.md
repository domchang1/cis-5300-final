# Scoring

The primary metric is **accuracy** on binary paraphrase labels; higher is better.
As stated in the proposal, we also report **F1 of the paraphrase class** (label `1`).
For gold labels \(y_i\) and predictions \(\hat y_i\) over \(N\) pairs,

\[
\operatorname{Accuracy} = \frac{1}{N}\sum_{i=1}^{N}\mathbf{1}[y_i=\hat y_i],
\qquad
F_1 = \frac{2\,TP}{2\,TP + FP + FN},
\]

where \(TP\), \(FP\) and \(FN\) count true positives, false positives and false
negatives for label `1`. F1 is defined as 0 when \(TP = 0\). Both are higher-is-better
and lie between 0 and 1.

Label `1` means paraphrase; label `0` means different meaning. Accuracy is the
standard headline measure for PAWS paraphrase identification (Zhang, Baldridge,
and He, 2019, [paper](https://research.google/pubs/paws-paraphrase-adversaries-from-word-scrambling/)),
and GLUE reports accuracy and F1 for MRPC paraphrase identification (Wang et al.,
2018, [paper](https://aclanthology.org/W18-5446/)).
F1 matters here because a model that rejects everything gets high accuracy on
mostly-negative data but F1 of 0.

`code/score.py` accepts a UTF-8, tab-separated gold file and prediction file. Each
needs `id` or `pair_id` plus `label`. The IDs must match exactly; row order need
not match.

```sh
python code/score.py data/paws_wiki/test.tsv predictions/simple-test.tsv
python code/score.py data/paws_wiki/test.tsv predictions/simple-test.tsv --metric both
```

By default it prints one number, accuracy, rounded to four decimal places.
`--metric f1` prints F1 instead and `--metric both` prints both, labeled:

```text
0.5580
```

```text
accuracy	0.5580
f1	0.0000
```

The example uses the label counts documented in `data/paws_wiki/README.md`:
4,464 of 8,000 test pairs have label `0`, the majority training label.

For diagnostic sets with an edit-type column, `--group-by edit_type` adds accuracy
for each edit type:

```sh
python code/score.py data/sentence_smith/chatgpt_source.tsv predictions/strong-sentence-smith.tsv --metric both --group-by edit_type
```

Always read the per-type numbers together with accuracy on the valid rewrites
(`paraphrase`): accuracy on a category containing only label `0` pairs cannot show
whether a system accepts true paraphrases.
